//! The HTTP surface: load a package once, then answer chat completions from the
//! replay.
//!
//! Everything here works against an already-loaded [`Session`](crate::Session):
//! the loader, the graph builder and the diagnostics stay in `main`. The pieces a
//! request actually needs are pure and live in `ember_core`
//! (`stage::hit_is_whole`, `stage::CacheState`), so this module is transport plus
//! bookkeeping.

use anyhow::{Context, Result};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use crate::contract_stage::{image_support_error, VisionCoverage, VisionLimits};
use crate::engram_resident::EngramResidentCounters;
use crate::feature_slots::FeatureSlotPool;
use crate::logprobs_live::{LanePublication, RequestedLane, StreamLogprobs};
use crate::logprobs_serve::{chat_logprobs_value, ChatLogprobRequest, LogprobHttpError};
use crate::prefix_cache::{
    AdapterIdentity, ContentDigest, ContentIdentityKind, ContextGeometry, ContinuationMode,
    EngramIdentity, KeyCheck, KeyField, PackageIdentity, PrefixIdentity, RenderIdentity, StateArm,
    StoreOutcome,
};
use crate::prefix_hook::{PrefixMetrics, ServingPrefixHook, Ticket};
use crate::prefix_policy::{
    self as policy, Decision as PolicyDecision, Images as PolicyImages, KvPool,
    Ownership as PrefixOwnership, RequestFacts, Route as PrefixRoute, Stream as PolicyStream,
};
use ember_core::contract::GraphContract;
use ember_core::kv_hygiene::KvHygiene;
use ember_core::logprobs::{LogprobGeometry, TokenLogprob};
use ember_core::mtp::EosPolicy;
use ember_core::page_pool::{KvPoolExhausted, PageLease, PagePool, PageTagCheck, PageTagMismatch};
use ember_core::plan::BufferBinding;
use ember_cuda::BatchFingerprint;
use sha2::{Digest as ShaDigest, Sha256};

use crate::contract_spec::SpecFrameOutcome;
use crate::prefill_batch::{BatchGraph, Plan, Refusal};
use crate::protocols::{
    self, OllamaDiscovery, ProtocolError, ResponsesContent, ResponsesInputItem,
    ResponsesItemStatus, ResponsesOutputKind, ResponsesRequest, ResponsesStatus, ResponsesStream,
    ResponsesToolChoice, WireProtocol,
};
#[cfg(test)]
use crate::session::staging_va;
use crate::session::{cached_slot, read_i64, read_pending, read_record_full, BackedPages};
use crate::{build_graphs, Session};

pub(crate) use crate::decode_batch::DecodeStep;
pub(crate) use crate::prefill_batch::PrefillBatch;
pub(crate) use crate::prefill_policy::PrefillPolicy;

// The accepted bearer tokens: one plain key and/or per-host SHA-256 digests.
pub(crate) mod api_keys;
// The bounded poll(2) front that replaces one reader thread per connection.
mod front;
pub(crate) use front::local_lane_witness_tables;
#[cfg(test)]
pub(crate) use front::LocalWitnessGuard;
// The Anthropic Files API store: upload, delete and document resolution.
mod files;
// Named Pinned Brain Anchors and HTTP/1.1 Transactional Continuations.
pub(crate) mod continuations;
// Non-blocking poll-front and dispatch-fallback `/tokenize` + `/detokenize`.
pub(crate) mod tokenize;
#[cfg(test)]
use self::front::old_read_http;

// The boot-time KV geometry and pool decisions.
mod kv_boot;
// The one bounded, typed SIGINT drain shared by every rank and the world front.
pub(crate) mod shutdown;
// SIGTERM / admin drain: refuse new requests, finish admitted ones, then stop.
pub(crate) mod drain;
// Lockstep DP-Attention + EP-MoE wave execution across W ranks.
pub(crate) mod dp_ep_wave;
// Background off-rank request preparation for DP-Attention + EP-MoE ranks.
pub(crate) mod dp_ep_prep;
// Chained zero-live DP-EP split execution (eliminating idle-rank midpoint syncs).
mod dp_ep_zero_live_split;
// The one publication choke point for a batch lane's client-visible bytes.
mod lane_sink;
// One hand-off per round from the round thread to the stream writers.
mod round_publisher;
// The SSE and completions response writers.
mod wire;
// Zero-recompute multi-choice (n > 1) fan-out on /v1/chat/completions.
mod chat_group;
pub(crate) use self::chat_group::*;
// Single-box interactive QoS request priority (`Interactive`, `Normal`, `Background`).
pub(crate) mod qos;
pub(crate) use qos::{
    apply_header_priority_to_req, apply_header_priority_to_shared_req, carry_priority,
    parse_priority_json, priority_from_req, RequestPriority,
};
// SIM4: the four-rank CPU replay simulator (tests only).
#[cfg(test)]
pub(crate) mod sim4;
// The recorded front-load ladder (tests only).
#[cfg(test)]
mod front_load;

pub(crate) use self::kv_boot::*;
pub(crate) use self::lane_sink::{LaneFact, LaneReplyRoute, LaneSink};
pub(crate) use self::wire::*;

// The request front end: media normalisation and request-side validation.
mod prefix_guard;
mod request;
// Zero-DOM raw-byte prefix and tool-menu cache for /v1/chat/completions.
pub(crate) mod raw_body_cache;
// Live host-cache byte gauges appended to /metrics by the front.
mod host_cache_metrics;
// Live per-GPU NVML hardware telemetry appended to /metrics by the front.
mod gpu_telemetry;

pub(crate) use self::prefix_guard::*;
pub(crate) use self::request::*;

// The prefix cache: prefix types, selection, lineage and the page-clear helpers.
mod cache;
mod cache_admit;
mod cache_events;
mod cache_glue;
mod dual_checkpoint;
mod packed_prefill;
mod plan;
mod prefill;
mod session_reclaim;

pub(crate) use self::cache::*;
pub(crate) use self::cache_admit::*;
pub(crate) use self::session_reclaim::*;
mod config;
pub(crate) use self::config::*;
mod waves;
pub(crate) use self::waves::*;
mod digest;
pub(crate) mod journal;
mod metrics;
pub(crate) use self::digest::DigestBoot;
pub(crate) use self::metrics::*;
// The boot self-test driver, gate and window state (docs/1119).
pub(crate) mod self_test;
// NUMA placement of a `--gpus` world (docs/numa-placement-998.md).
pub(crate) mod placement;
// The open-file budget of a `--gpus` world (RLIMIT_NOFILE).
pub(crate) mod open_files;
// Opt-in host-side round timing (`EMBER_TRACE_HOST=1`).
mod host_trace;
pub(crate) use self::host_trace::*;
mod answer;
pub(crate) use self::answer::*;
mod pages;
mod warm;
pub(crate) use self::pages::*;
mod contract;
mod ladder;
pub(crate) mod mtp;
pub(crate) use self::contract::*;
pub(crate) use self::mtp::packed_mask::MaskLane;
#[cfg(test)]
pub(crate) use self::mtp::{cohort_plan_min_lanes, WIDE_COHORT_PLAN_MIN_LANES};
pub(crate) use self::mtp::{CohortKind, CohortPlan, LegacyKind, LegacyRound};
mod engram;
mod net;
pub(crate) use self::net::*;
mod failure;
pub(crate) use self::failure::*;
mod admission;
pub(crate) use self::admission::*;
mod replies;
pub(crate) use self::replies::*;
mod timings;
pub(crate) use self::timings::*;
mod width;
pub(crate) use self::width::*;
mod boot;
mod cache_boot;
pub(crate) use self::boot::*;
mod batch;
pub(crate) use self::batch::*;
mod transfer;
pub(crate) use self::transfer::*;
mod chat;
pub(crate) use self::chat::*;
// The request-level test switches behind `--allow-test-requests`.
mod test_requests;
pub(crate) use self::test_requests::*;
mod admit;
mod handle;
mod host_stop;
mod run;
pub(crate) use self::run::*;
mod lanes;
pub(crate) use self::lanes::*;
mod completion;
pub(crate) use self::completion::*;
mod native;
pub(crate) use self::native::*;
mod render;
pub(crate) use self::render::*;
mod responses;
pub(crate) use self::responses::*;
mod stream;
#[cfg(target_os = "linux")]
mod stream_mux;
pub(crate) use self::stream::*;
mod wave_plan;
pub(crate) use self::wave_plan::*;
mod census;
pub(crate) use self::census::{RoundCensus, RoundSplit};
pub(crate) mod round_account;
pub(crate) use self::round_account::RoundSpan;
mod planner_summary;
pub(crate) use self::planner_summary::PlannerSummary;
mod device_perf;
mod live_tokens;
pub(crate) mod phase_metrics;
pub(crate) use self::device_perf::{
    write_shape_metric, DevicePerf, DevicePerfSummary, PendingPerf, PerfRow, Shape, ShapeFamily,
    TimelineEventPool,
};
mod round_trace;
pub(crate) use self::round_trace::{DenseLaunchTrace, RoundArm, WorldRoundTrace};
mod round_journal;
pub(crate) use self::round_journal::RoundJournal;
pub(crate) mod boot_overlap;
mod continuous;
mod decode_agreement;
mod dense;
pub(crate) mod dual_mode_probe;
mod gate_skew;
mod host_tier;
mod launch;
mod publication;
mod queued;
pub(crate) use self::queued::QueueRefusal;
mod reply_continue;
mod snapshot_overflow;
pub(crate) use self::snapshot_overflow::{
    boot_host_overflow_rows, RowAt, SnapshotOverflow, DEFAULT_SNAPSHOT_OVERFLOW_ROWS, TRANSFER_ROWS,
};
#[cfg(test)]
pub(crate) use self::snapshot_overflow::{overflow_rows, snapshot_overflow_rows, RowCopyProbe};
mod speculative_only;
pub(crate) use self::speculative_only::Speculation;
pub(crate) mod stall;
mod step_plan;
pub(crate) mod trace_sim;
mod tuning;
pub(crate) use self::step_plan::PreparedStepPlan;

/// C13 single-lane staging.
///
/// The module owns both the copy pipeline and the counters a launch reports to
/// the profiler. `StagedCounts` has private fields and no public constructor:
/// the only way production can account a launch's HtoD traffic is to run it
/// through this pipeline, so the staging seam cannot be replaced by an inline
/// loop that computes its own counters.
mod staging {
    /// Calls and bytes staged for one launch. Fields are private to this
    /// module by design; production reads them through the accessors.
    #[derive(Debug, Clone, Copy, Default)]
    pub(super) struct StagedCounts {
        calls: u32,
        bytes: u64,
    }

    impl StagedCounts {
        pub(super) fn calls(self) -> u32 {
            self.calls
        }

        pub(super) fn bytes(self) -> u64 {
            self.bytes
        }
    }

    impl std::ops::AddAssign for StagedCounts {
        fn add_assign(&mut self, other: Self) {
            self.calls += other.calls;
            self.bytes += other.bytes;
        }
    }

    /// Stage one launch's host buffers on the copy stream and join it exactly
    /// once.
    ///
    /// `staged` owns every source for the whole call because an asynchronous
    /// copy retains its host pointer until the stream drains. Copies stay in
    /// block order on the one stream, so same-address writes keep their FIFO
    /// order. A rejected copy still joins the stream before returning: earlier
    /// sources must not be dropped while CUDA may still read them.
    #[cfg(test)]
    pub(super) fn stage_async_copies<F, G>(
        staged: &[(u64, Vec<u8>, String)],
        mut copy: F,
        mut sync: G,
    ) -> anyhow::Result<StagedCounts>
    where
        F: FnMut(u64, &[u8], &str) -> anyhow::Result<()>,
        G: FnMut() -> anyhow::Result<()>,
    {
        let mut counts = StagedCounts::default();
        for (va, data, label) in staged {
            if let Err(error) = copy(*va, data, label) {
                let _ = sync();
                return Err(error);
            }
            counts.calls += 1;
            counts.bytes += data.len() as u64;
        }
        sync()?;
        Ok(counts)
    }

    /// Borrowed staging payload for one launch write, avoiding per-launch
    /// `Vec<u8>` and `String` clones while keeping every host source alive
    /// until `sync()` completes.
    enum StagedPayload<'a> {
        Borrowed(&'a [u8]),
        Pending8([u8; 8]),
        Pending4([u8; 4]),
        Zero(usize),
    }

    impl<'a> StagedPayload<'a> {
        #[inline]
        fn as_slice<'b>(&'b self, zero: &'b [u8]) -> &'b [u8]
        where
            'a: 'b,
        {
            match self {
                Self::Borrowed(bytes) => bytes,
                Self::Pending8(bytes) => bytes.as_slice(),
                Self::Pending4(bytes) => bytes.as_slice(),
                Self::Zero(len) => &zero[..*len],
            }
        }
    }

    /// Assemble one launch's host writes and stage them through
    /// `copy` + `sync` without cloning each write's `Vec<u8>` payload or
    /// buffer-name `String`.
    ///
    /// This is the C13 seam the production ladder calls: the pending-token
    /// substitution, the zero-filled fallback for a length-only capture, the
    /// restore probe and the single join all live here. `resolve` maps a frame
    /// write to its device VA; `copy` and `sync` drive the one copy stream.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_launch_block<F, G, H>(
        block: &[&ember_core::frame::FrameWrite],
        launch: usize,
        graph: &str,
        last_sample: i64,
        trace_resume: bool,
        mut resolve: F,
        mut copy: G,
        mut sync: H,
    ) -> anyhow::Result<StagedCounts>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> anyhow::Result<u64>,
        G: FnMut(u64, &[u8], &str) -> anyhow::Result<()>,
        H: FnMut() -> anyhow::Result<()>,
    {
        let mut staged: Vec<(u64, StagedPayload<'_>, &str)> = Vec::with_capacity(block.len());
        let mut max_zero = 0usize;
        for w in block {
            let va = resolve(w)?;
            // The decode ladder stages a placeholder token; the token the
            // previous launch sampled is what the graph must consume.
            let payload = if w.buffer == "pending_token_ids" && last_sample >= 0 {
                if w.len == 8 {
                    StagedPayload::Pending8(last_sample.to_le_bytes())
                } else {
                    StagedPayload::Pending4((last_sample as i32).to_le_bytes())
                }
            } else if let Some(data) = w.data.as_deref() {
                StagedPayload::Borrowed(data)
            } else {
                max_zero = max_zero.max(w.len);
                StagedPayload::Zero(w.len)
            };
            staged.push((va, payload, w.buffer.as_str()));
        }
        let zero = if max_zero > 0 {
            vec![0u8; max_zero]
        } else {
            Vec::new()
        };
        if trace_resume {
            for (_, payload, buffer) in &staged {
                if matches!(
                    *buffer,
                    "state_source_slots"
                        | "state_destination_slots"
                        | "state_expected_consumed"
                        | "state_operation"
                        | "request_state_rows"
                ) {
                    let data = payload.as_slice(&zero);
                    let words: Vec<i64> = data
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    serve_err!("[ resume ] {launch} {graph:<18} {buffer} = {words:?}");
                }
            }
        }
        let mut counts = StagedCounts::default();
        for (va, payload, label) in &staged {
            let data = payload.as_slice(&zero);
            if let Err(error) = copy(*va, data, label) {
                let _ = sync();
                return Err(error);
            }
            counts.calls += 1;
            counts.bytes += data.len() as u64;
        }
        sync()?;
        Ok(counts)
    }

    /// [`stage_launch_block`] backed by a reusable [`PrefillStage`] (locked
    /// pinned [`crate::session::RoundUploadArena`] + persistent zero fill),
    /// eliminating per-launch zero allocations and CUDA driver pageable-buffer
    /// staging stalls in `run_contract`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_launch_block_pinned<F, G, H>(
        stage: &mut PrefillStage,
        block: &[&ember_core::frame::FrameWrite],
        launch: usize,
        graph: &str,
        last_sample: i64,
        trace_resume: bool,
        mut resolve: F,
        mut copy: G,
        mut sync: H,
    ) -> anyhow::Result<StagedCounts>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> anyhow::Result<u64>,
        G: FnMut(u64, &[u8], &str) -> anyhow::Result<()>,
        H: FnMut() -> anyhow::Result<()>,
    {
        if block.is_empty() {
            sync()?;
            return Ok(StagedCounts::default());
        }
        if stage.arena.is_none() && !stage.lock_failed {
            match crate::session::RoundUploadArena::new(PREFILL_STAGE_BYTES) {
                Ok(arena) => stage.arena = Some(arena),
                Err(_) => stage.lock_failed = true,
            }
        }
        let mut staged: Vec<(u64, StagedPayload<'_>, &str)> = Vec::with_capacity(block.len());
        let mut total = 0usize;
        let mut max_zero = 0usize;
        for w in block {
            let va = resolve(w)?;
            let payload = if w.buffer == "pending_token_ids" && last_sample >= 0 {
                if w.len == 8 {
                    StagedPayload::Pending8(last_sample.to_le_bytes())
                } else {
                    StagedPayload::Pending4((last_sample as i32).to_le_bytes())
                }
            } else if let Some(data) = w.data.as_deref() {
                StagedPayload::Borrowed(data)
            } else {
                max_zero = max_zero.max(w.len);
                StagedPayload::Zero(w.len)
            };
            let len = match &payload {
                StagedPayload::Borrowed(bytes) => bytes.len(),
                StagedPayload::Pending8(_) => 8,
                StagedPayload::Pending4(_) => 4,
                StagedPayload::Zero(len) => *len,
            };
            total = total
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("contract staging bytes overflow usize"))?;
            staged.push((va, payload, w.buffer.as_str()));
        }
        if stage.zero.len() < max_zero {
            stage.zero.resize(max_zero, 0);
        }
        if trace_resume {
            for (_, payload, buffer) in &staged {
                if matches!(
                    *buffer,
                    "state_source_slots"
                        | "state_destination_slots"
                        | "state_expected_consumed"
                        | "state_operation"
                        | "request_state_rows"
                ) {
                    let data = payload.as_slice(&stage.zero);
                    let words: Vec<i64> = data
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    serve_err!("[ resume ] {launch} {graph:<18} {buffer} = {words:?}");
                }
            }
        }
        let mut counts = StagedCounts::default();
        match stage.arena.as_mut() {
            Some(arena) => {
                arena.begin_round(total)?;
                let mut copies = Vec::with_capacity(staged.len());
                for (va, payload, label) in &staged {
                    let (offset, len) = match payload {
                        StagedPayload::Zero(len) => (arena.put_filled(*len, 0)?, *len),
                        _ => {
                            let data = payload.as_slice(&stage.zero);
                            (arena.put(data)?, data.len())
                        }
                    };
                    copies.push((*va, offset, len, *label));
                }
                for (va, offset, len, label) in copies {
                    if let Err(error) = copy(va, arena.get(offset, len), label) {
                        if sync().is_err() {
                            std::mem::forget(stage.arena.take());
                        }
                        return Err(error);
                    }
                    counts.calls += 1;
                    counts.bytes += len as u64;
                }
                if let Err(error) = sync() {
                    std::mem::forget(stage.arena.take());
                    return Err(error);
                }
            }
            None => {
                for (va, payload, label) in &staged {
                    let data = payload.as_slice(&stage.zero);
                    if let Err(error) = copy(*va, data, label) {
                        let _ = sync();
                        return Err(error);
                    }
                    counts.calls += 1;
                    counts.bytes += data.len() as u64;
                }
                sync()?;
            }
        }
        Ok(counts)
    }

    /// One prefill ladder's locked staging for a rung's frame writes.
    ///
    /// The ladder runs on the serving thread; each rung fills the arena and
    /// issues one asynchronous copy per write, then joins the serving stream
    /// before the next rung may reuse the bytes. A boot whose first lock fails
    /// keeps pageable copies for the rest of the ladder rather than refusing
    /// the request.
    #[derive(Default)]
    pub(crate) struct PrefillStage {
        arena: Option<crate::session::RoundUploadArena>,
        /// One zero fill, grown to the widest length-only write and reused by
        /// every rung.
        zero: Vec<u8>,
        /// Whether the arena lock has already failed, so a boot without locked
        /// memory does not retry a driver allocation on every rung.
        lock_failed: bool,
        /// Cached O(W + L) launch index over the ladder's frame writes so each
        /// rung fetches its own block in O(block) time instead of O(W).
        pub(super) launch_index: Option<ember_core::frame::LaunchIndex>,
    }

    /// Bytes the first arena lock asks for. The in-tree gb202 rung stages
    /// 179,436 B; the arena grows if a package stages more.
    const PREFILL_STAGE_BYTES: usize = 256 << 10;

    /// Stage one prefill rung's frame writes from the ladder's locked arena.
    ///
    /// Every write is copied on every rung. A prefill contract declares its
    /// inputs but no outputs, so a byte-identical value from the previous rung
    /// is not proof that the device buffer still holds it; only the full copy
    /// is bit-identical. (The speculative round can skip because its captured
    /// program is known not to write its control buffers back.) The bytes,
    /// addresses and order are the synchronous path's; only the transport
    /// changes.
    ///
    /// The caller must have the serving stream idle. The one `sync` here joins
    /// the batch before the arena can be refilled, so an error path never frees
    /// a source under an in-flight copy.
    pub(super) fn stage_prefill_block<F, G, H>(
        stage: &mut PrefillStage,
        block: &[&ember_core::frame::FrameWrite],
        mut resolve: F,
        mut copy: G,
        mut sync: H,
    ) -> anyhow::Result<StagedCounts>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> anyhow::Result<u64>,
        G: FnMut(u64, &[u8], &str) -> anyhow::Result<()>,
        H: FnMut() -> anyhow::Result<()>,
    {
        if block.is_empty() {
            return Ok(StagedCounts::default());
        }
        if stage.arena.is_none() && !stage.lock_failed {
            match crate::session::RoundUploadArena::new(PREFILL_STAGE_BYTES) {
                Ok(arena) => stage.arena = Some(arena),
                Err(_) => stage.lock_failed = true,
            }
        }
        // Resolve every destination before copying anything: a bad frame
        // write is a typed error with no copy in flight.
        let mut destinations = Vec::with_capacity(block.len());
        let mut total = 0usize;
        let mut max_zero = 0usize;
        for write in block {
            let va = resolve(write)?;
            let len = write.data.as_ref().map_or(write.len, Vec::len);
            total = total
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("prefill staging bytes overflow usize"))?;
            if write.data.is_none() {
                max_zero = max_zero.max(len);
            }
            destinations.push((va, len));
        }
        // Grow the zero fill before any copy is enqueued. The pageable
        // fallback hands these bytes to the driver until `sync`, so a later
        // `resize` would free them under an in-flight copy.
        if stage.zero.len() < max_zero {
            stage.zero.resize(max_zero, 0);
        }
        let mut counts = StagedCounts::default();
        match stage.arena.as_mut() {
            Some(arena) => {
                arena.begin_round(total)?;
                // Fill the whole arena before enqueueing a copy: no copy can
                // read bytes a later `put` overwrites.
                let mut copies = Vec::with_capacity(block.len());
                for (write, (va, len)) in block.iter().zip(&destinations) {
                    let offset = arena.put(prefill_write_bytes(&stage.zero, write, *len))?;
                    copies.push((*va, offset, *len, write.buffer.as_str()));
                }
                for (va, offset, len, label) in copies {
                    if let Err(error) = copy(va, arena.get(offset, len), label) {
                        let _ = sync();
                        return Err(error);
                    }
                    counts.calls += 1;
                    counts.bytes += len as u64;
                }
            }
            None => {
                for (write, (va, len)) in block.iter().zip(&destinations) {
                    let data = prefill_write_bytes(&stage.zero, write, *len);
                    if let Err(error) = copy(*va, data, &write.buffer) {
                        let _ = sync();
                        return Err(error);
                    }
                    counts.calls += 1;
                    counts.bytes += *len as u64;
                }
            }
        }
        sync()?;
        Ok(counts)
    }

    impl PrefillStage {
        /// Leak any locked arena on SIGINT/stop teardown so `cuMemFreeHost` is
        /// never invoked against a dead or busy CUDA context (#563).
        pub(super) fn forget_for_stop(&mut self) {
            if let Some(arena) = self.arena.take() {
                std::mem::forget(arena);
            }
        }
    }

    #[cfg(test)]
    impl PrefillStage {
        /// A ladder whose arena lock already failed, so a test drives the
        /// pageable fallback even when it runs with CUDA available.
        pub(super) fn pageable() -> Self {
            Self {
                lock_failed: true,
                ..Self::default()
            }
        }

        pub(super) fn has_arena(&self) -> bool {
            self.arena.is_some()
        }
    }

    /// A write's bytes, or the shared zero fill for a length-only capture.
    fn prefill_write_bytes<'a>(
        zero: &'a [u8],
        write: &'a ember_core::frame::FrameWrite,
        len: usize,
    ) -> &'a [u8] {
        match write.data.as_deref() {
            Some(data) => data,
            None => &zero[..len],
        }
    }
}

/// The deterministic token publications a CPU replay substitutes for the
/// CUDA ladder. The rest of the request is the production path: HTTP routing,
/// media ingress, admission, the single-request sink, `chat_reply` and the SSE
/// terminal writers.
#[cfg(test)]
struct ScriptedRun {
    /// One token per publication. Publishing after every token exercises the
    /// sink's holdback and final-flush boundaries exactly as a decode loop does.
    tokens: Vec<u32>,
    /// Whether the scripted stream ended on a package stop id.
    stopped: bool,
    /// The prompt-boundary checkpoint the substituted ladder's split snapshot
    /// would have accepted; it becomes the request's `ContractRun::cache_boundary`.
    /// Zero means the ladder launched no split snapshot. The real ladder reads
    /// it from the snapshot's completion row.
    cache_boundary: usize,
    /// What the production generator saw when `handle_request` reached it.
    seen_images: usize,
    seen_audio_tokens: u32,
    /// Graph names the last staged ladder planned, in launch order. The
    /// scripted ladder replaces the device launch, not the plan, so a CPU
    /// replay still proves which prefill/vision rungs the request selected.
    prefill_graphs: Vec<String>,
    /// Run the production `stage_contract_prefill` even though the scripted
    /// ladder stands in for the device launch. A test that needs the planned
    /// rungs opts in; the default keeps every other replay's old path.
    stage_prefill: bool,
    /// State-transfer completion rows `prefill_launch`'s CPU replay reads in
    /// place of the device, keyed by `(launch index, physical slot)`. A test
    /// that leaves a launch out gets the good row its facts imply. A key
    /// listed more than once scripts that row's successive copies (the MTP
    /// rung read takes them in order and repeats the last), so a test can
    /// hand the settle loop a stale first copy.
    prefill_rows: Vec<(usize, i64, ember_core::completion::RecordHeader)>,
    /// The `(launch index, physical slot)` row reads the MTP rung replay has
    /// answered, in order; it picks the next scripted copy.
    prefill_row_reads: std::cell::RefCell<Vec<(usize, i64)>>,
    /// Sampling publications the CPU replay hands to `prefill_publish`, keyed
    /// by `(launch index, physical slot)`: the tokens the launch published and
    /// the pending page it left. A launch the test leaves out publishes
    /// nothing and leaves the staged `-1` sentinel, the sampler's fail-closed
    /// return.
    prefill_publications: Vec<(usize, i64, Vec<u32>, i64)>,
    /// Rungs that fail before their launch, keyed by `(launch index, physical
    /// slot)`. A test injects a device-side rung error after a refused state
    /// transfer to drive the mid-wave failure branch.
    prefill_errors: Vec<(usize, i64)>,
}

#[cfg(test)]
impl ScriptedRun {
    /// The next scripted copy of row `(launch, slot)`: the n-th read answers
    /// the n-th row listed for the key, and the last one answers every later
    /// read. `None` when the test scripted no row for the key.
    fn next_prefill_row(
        &self,
        launch: usize,
        slot: i64,
    ) -> Option<ember_core::completion::RecordHeader> {
        let copies: Vec<_> = self
            .prefill_rows
            .iter()
            .filter(|(k, row_slot, _)| *k == launch && *row_slot == slot)
            .map(|(_, _, row)| *row)
            .collect();
        let mut reads = self.prefill_row_reads.borrow_mut();
        let taken = reads.iter().filter(|read| **read == (launch, slot)).count();
        reads.push((launch, slot));
        copies
            .get(taken.min(copies.len().saturating_sub(1)))
            .copied()
    }
}

/// How many finished lanes' token witnesses are retained. The world front
/// reads a record immediately after the cohort's answers, so a few hundred is
/// ample; the bound only stops a long replay from accumulating them.
const LANE_WITNESS_CAPACITY: usize = 4096;

/// The committed-token witness of one finished lane, as the continuous world
/// front reads it.
///
/// The digest covers the lane's committed token ids in order: the published
/// ids in `Live::out`, the terminal id a dense lane leaves only in
/// `Live::pending`, and `usage` (which counts a suppressed terminal the answer
/// does not publish). Ids never cross the internal surface; the front compares
/// digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LaneWitnessRecord {
    pub(crate) digest: String,
    pub(crate) tokens: usize,
    pub(crate) usage: usize,
    /// Whether the digest is provable from the lane's published answer and
    /// counters. A dense lane with `ignore_eos`/`min_tokens` can suppress a
    /// terminal id between published tokens; that id is neither in `out` nor
    /// in `pending`, so the record is inexact and the front falls back to the
    /// body comparison.
    pub(crate) exact: bool,
    /// Two lanes shared one front stamp (a multi-choice request): neither
    /// record can be attributed to the front's lane, so the front falls back.
    pub(crate) ambiguous: bool,
}

/// A bounded first-in/first-out table of per-lane token witnesses, keyed by the
/// front's request stamp.
///
/// The table is shared with the rank's front (an `Arc` behind a lock): the
/// world front reads a lane's record as soon as that lane finalizes, while the
/// dispatch loop is still inside the wave. The record is written once, so the
/// early reader cannot see a later mutation of the same key.
#[derive(Default, Clone)]
pub(crate) struct LaneWitnessTable {
    inner: std::sync::Arc<std::sync::Mutex<LaneWitnessInner>>,
}

#[derive(Default)]
struct LaneWitnessInner {
    records: std::collections::HashMap<String, LaneWitnessRecord>,
    order: std::collections::VecDeque<String>,
}

impl LaneWitnessTable {
    fn inner(&self) -> std::sync::MutexGuard<'_, LaneWitnessInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn record(&self, key: String, record: LaneWitnessRecord) {
        let mut inner = self.inner();
        if let Some(existing) = inner.records.get_mut(&key) {
            existing.ambiguous = true;
            return;
        }
        inner.records.insert(key.clone(), record);
        inner.order.push_back(key);
        while inner.records.len() > LANE_WITNESS_CAPACITY {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            inner.records.remove(&oldest);
        }
    }

    pub(crate) fn lookup(&self, key: &str) -> Option<LaneWitnessRecord> {
        self.inner()
            .records
            .get(key)
            .filter(|record| !record.ambiguous)
            .cloned()
    }

    #[cfg(test)]
    fn recorded(&self) -> usize {
        self.inner().records.len()
    }
}

/// A digest over exactly the lane records named by `stamps`, in the order the
/// world front listed them, and whether every one of them is exact.
///
/// This is the continuous cohort's completion witness. Unlike
/// `/internal/record`'s whole-table digest, the table can advance while the
/// front reads rank after rank: a join finishing another lane inserts a new
/// record but changes none of this cohort's, because a record is written once
/// at its lane's finalization and keyed by the front's stamp. A missing or
/// ambiguous record returns `None` (the front falls back to body agreement)
/// rather than a digest that only covers part of the cohort.
pub(crate) fn cohort_witness_digest(
    table: &LaneWitnessTable,
    stamps: &[&str],
) -> Option<(String, bool)> {
    use sha2::Digest as _;
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"ember-cohort-witness-v1");
    hasher.update((stamps.len() as u64).to_le_bytes());
    let mut exact = true;
    {
        let inner = table.inner();
        for stamp in stamps {
            let record = inner.records.get(*stamp).filter(|r| !r.ambiguous)?;
            hasher.update((stamp.len() as u64).to_le_bytes());
            hasher.update(stamp.as_bytes());
            hasher.update((record.digest.len() as u64).to_le_bytes());
            hasher.update(record.digest.as_bytes());
            hasher.update((record.tokens as u64).to_le_bytes());
            hasher.update((record.usage as u64).to_le_bytes());
            hasher.update([u8::from(record.exact)]);
            exact &= record.exact;
        }
    }
    let digest = hasher.finalize();
    Some((hex::encode(digest), exact))
}

/// A digest over one lane's committed token ids. Length prefixes keep the
/// encoding unambiguous for a lane of any size.
fn lane_witness_digest(tokens: &[u32], pending: i64, usage: usize) -> String {
    let mut bytes = Vec::with_capacity(32 + tokens.len() * 4);
    bytes.extend_from_slice(b"ember-lane-witness-v1");
    bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes.extend_from_slice(&pending.to_le_bytes());
    bytes.extend_from_slice(&(usage as u64).to_le_bytes());
    hex::encode(ember_core::crypto::sha256(&bytes))
}

/// One `name=value` pair from a query string, exactly as the route received it.
fn query_value<'a>(query: &'a str, name: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=')?;
        (key == name).then_some(value)
    })
}

/// World-wide identity shared by every rank's model card after preflight.
struct ServedOverlay {
    package: String,
    deployment: String,
    nodes_replaced: usize,
}

/// One loaded package, ready to answer requests.
///
/// Owner-rank lifetime hold protecting physical KV pages being read
/// asynchronously over PCIe BAR1 by sibling ranks' `p2p_stream`s during an
/// in-flight `Wide -> Narrow` Phase-1 mirror.
///
/// While `active_pages` is non-empty (only during the 1–2 Wide steps between
/// `BeginPhase1Mirror` and `CommitWideToNarrow` / `AbortPhase1Mirror`), any
/// finishing owner lane lease or evicted `SessionCache` entry whose physical
/// pages overlap `active_pages` is deferred here rather than cleared by
/// `kv_hygiene` or returned to `kv_pool`, and any existing `SessionCache`
/// entry backing `active_pages` carries an extra reader pin blocking both
/// eviction and Two-Tier VMM demotion until every peer rank has synchronized.
#[derive(Default)]
pub(in crate::serve) struct Phase1SourceHold {
    pub(in crate::serve) active_pages: std::collections::HashSet<u32>,
    pub(in crate::serve) held_leases: Vec<ember_core::PageLease>,
    pub(in crate::serve) held_entries: Vec<CachedPrefix>,
    pub(in crate::serve) pinned_seqs: Vec<u64>,
}

impl Phase1SourceHold {
    #[inline]
    pub(in crate::serve) fn is_active(&self) -> bool {
        !self.active_pages.is_empty()
            || !self.held_leases.is_empty()
            || !self.held_entries.is_empty()
            || !self.pinned_seqs.is_empty()
    }
}

/// Reusable resident `PrefixLookup` + `BlockChain` captured by a pre-admission
/// Wide P2P hydration probe when hydration did not mutate `Serving::cached`.
///
/// Consumed once by the immediately following `prefix_admit_inner` call only
/// when `(ring_key, domain, page_tokens, tokens_ptr, tokens_len, dense_reader,
/// budget)` match verbatim, eliminating the duplicate `resident_prefix_lookup`
/// and `PromptTokenCache` mutex probe on every Wide join.
pub(in crate::serve) struct CachedResidentLookup {
    pub(in crate::serve) ring_key: (u64, u64),
    pub(in crate::serve) domain: [u8; 32],
    pub(in crate::serve) page_tokens: usize,
    pub(in crate::serve) tokens_ptr: usize,
    pub(in crate::serve) tokens_len: usize,
    pub(in crate::serve) dense_reader: bool,
    pub(in crate::serve) budget: u32,
    pub(in crate::serve) chain: std::sync::Arc<crate::session_cache::BlockChain>,
    pub(in crate::serve) lookup: PrefixLookup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve) enum DeferredJoinHeadKey {
    Prepared {
        box_ptr: usize,
        enqueued_at: Option<std::time::Instant>,
    },
    Raw {
        body_ptr: usize,
        enqueued_at: std::time::Instant,
    },
    PrepInFlight {
        body_ptr: usize,
        enqueued_at: std::time::Instant,
    },
}

/// Rank-local snapshot captured when `admit_deferred_dp_ep_joins_with_fleet`
/// defers the `Prepared` queue head with `AdmitWaitReason::VramTierBusy`.
/// Subsequent calls within the same step or across decode steps skip redundant
/// hydration/lookup/VMM-reclaim probes in O(1) while every unblocking resource
/// remains unchanged and the same `Prepared` join remains at the front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve) struct VramBusyGate {
    pub(in crate::serve) head_key: DeferredJoinHeadKey,
    pub(in crate::serve) vram_free: usize,
    pub(in crate::serve) host_vmm_free: usize,
    pub(in crate::serve) live_lanes: usize,
    pub(in crate::serve) cached_ring_key: (u64, u64),
    pub(in crate::serve) in_flight_vram_pages: usize,
    pub(in crate::serve) unsettled_promoted_slots: usize,
    pub(in crate::serve) phase1_hold_active: bool,
    pub(in crate::serve) p2p_pin_release_epoch: u64,
    pub(in crate::serve) prepark_slot: Option<i64>,
    pub(in crate::serve) peer_block_epoch: u64,
    pub(in crate::serve) peer_block_reclaimable: usize,
}

/// This is the state a server keeps between requests: the CUDA context, the
/// instantiated graphs, the protocol template and the PLE table. Everything
/// request-specific (the prompt, its frame, its generation) is built per call.
pub(crate) struct Serving {
    /// Dropped before the session: the workers, pinned staging planes and
    /// CUDA events need the context `Session` owns.
    engram_delivery: Option<crate::engram_delivery::MailboxDelivery>,
    /// The rank's one device scratch for a gated lookahead drain's
    /// `request_pending_token` snapshot. The drain copies the page into it
    /// before staging the successor; the next drain overwrites it only after
    /// the previous read (or with no reader) in serving-stream order. Declared
    /// before the session so its allocation is freed while the context lives.
    pending_page_scratch: Option<PendingPageScratch>,
    s: SessionSlot,
    /// The opt-in replayable request-body capture (`--capture-dir`). `None` on
    /// the default boot: the two serving seams' capture call is one `if let`.
    capture: Option<std::sync::Arc<crate::dogfood::RequestCapture>>,
    /// The package's declared generation-logprob geometry. `None` means absent
    /// (or malformed/unproven and therefore unusable), never an implicit top-K
    /// guess.
    logprob_geometry: Option<LogprobGeometry>,
    /// Why an otherwise-declared generation surface is unusable. Kept separate
    /// from `None` so a request gets the named package defect instead of the
    /// generic `logprobs_unavailable`.
    logprob_surface_error: Option<crate::logprobs_claim::SurfaceError>,
    /// The scored-prefill (prompt logprob) declaration PR #49 emits. Detected
    /// separately so a request can name the surface and the producer gap
    /// rather than answer the generic generation-only refusal (docs/87).
    prompt_logprob_surface: PromptLogprobSurface,
    /// The opt-in raw-logit window for GPU acceptance (`EMBER_SERVE_LOGITS_DUMP`).
    logits_dump: Option<crate::logprobs_live::LogitsDump>,
    /// A validated grammar capability (`Facts.f12` + trio + consumer node).
    /// `None` serves unconstrained requests only and refuses grammar requests.
    grammar: Option<crate::grammar_serve::GrammarBoot>,
    /// Staging from the package's contracts instead of a captured template.
    contract: bool,
    /// The package's declarations, parsed once at boot. Every request stages
    /// from these instead of re-reading the 8 MiB manifest tail (docs/60).
    contracts: crate::contract_stage::PackageContracts,
    /// The namespace the package was keyed under: a mismatch surfaces as
    /// `InvalidTag` and reads exactly like damaged crypto.
    namespace: &'static str,
    /// The model id and context the package declares.
    model_id: String,
    /// The applied experimental overlay, if this boot selected one. `None` is
    /// the stock boot; discovery then omits the `flare.overlay` block.
    overlay: Option<ServedOverlay>,
    /// Serving-instance discovery time; the `created` on the model card.
    discovery_created: u64,
    max_tokens: u64,
    /// Entries in one `page_tables` row, or 0 when the plan has no such buffer.
    /// A page id past the row cannot be staged, so the row bounds the request
    /// exactly as the declared context does - but only for a boot whose plan
    /// declares the buffer. A contract/static-slice boot without one keeps the
    /// declared window (see [`crate::session::page_table_reach`], whose `1` is
    /// a real row width even when the buffer is absent).
    page_table_reach: u64,
    /// The committed-header keep-alive interval; zero disables it. See
    /// [`SSE_KEEPALIVE_DEFAULT_SECS`].
    sse_keepalive: std::time::Duration,
    /// The prefill chunk the boot selected; advertised on the model card.
    prefill_chunk: u64,
    /// Cohort prefill policy. The signed execution table is the only source of a
    /// graph's width; a `batch_capacity: 1` prefill graph is never staged with
    /// more than one lane's rows.
    prefill_batch: PrefillBatch,
    /// Signed prefill graphs with `batch_capacity > 1`, smallest token bucket first.
    prefill_batches: Vec<BatchGraph>,
    /// Whether any of those candidates binds a launch-wide sampling or budget input.
    prefill_shared_sampling: bool,
    /// Whether the cohort gate has printed its one boot-time decision. The
    /// gate is a property of the package, not of a wave; repeating the refusal
    /// on every admission would bury the request lines.
    cohort_logged: bool,
    /// M22 decode attention policy: `auto` (the ember heads kernel) or
    /// `package` (the split kernel the publisher baked).
    decode_attn: DecodeAttn,
    /// Phase-5 dense decode step policy. `ember` replaces a decode graph's
    /// split/fold pair and FP8 GEMV with the owned multi-row kernels when one
    /// all-or-nothing selection validates every node; `package` is the default
    /// and leaves the signed graph untouched.
    decode_step: DecodeStep,
    /// Dense wave scheduler (`--decode-wave`). `per-lane` decomposes a wide
    /// wave into one `decode1` launch per lane; `batched` keeps the multi-row
    /// `decodeN` launch; `serial` keeps the one-request wave.
    decode_wave: DecodeWave,
    /// Captured decode widths the exact-width ladder must not select
    /// (`--decode-exclude-widths`). Empty by default on every wave; an
    /// explicit list is a diagnostic for `--decode-wave batched`.
    decode_exclude: DecodeExclusions,
    /// Graphs whose owned-step selection was refused, so the one boot-time
    /// warning per graph is not repeated on every step.
    decode_step_refusals: std::collections::BTreeSet<String>,
    /// Whether the loaded package cubin exports `attn_prefill_kernel`.
    lane_attn_available: bool,
    /// The image processor's pixel bounds, if the package declares any.
    image_bounds: (u64, u64),
    image_geometry: Option<crate::contract_stage::ImageFrontend>,
    /// AC-coupled RMS floor for the audio no-speech gate. `0.0` disables the
    /// gate; the default is the compiled no-speech floor (`docs/84`).
    audio_silence_rms: f32,
    /// Vision feature slots leased by in-flight image requests. One request owns
    /// one slot for all of its images; a text request owns none. The pool has one
    /// slot: only arena slot 0 has been measured as a publish destination, so a
    /// second slot would replace a clear refusal with a silent wrong answer until
    /// a package is measured publishing there (docs/80, "Several images" in
    /// docs/28).
    feature_slots: FeatureSlotPool,
    defaults: Defaults,
    /// Cached prefixes, most recent first. Each owns the snapshot row its closing
    /// snapshot wrote; the row is only reused once the prefix that held it has been
    /// evicted, so a restore can never read a slot a later request overwrote.
    cached: CachedRing,
    /// Incremental O(1) endpoint-hash `BlockChain` index synchronized with
    /// `self.cached` by `(ring_id, epoch)`.
    resident_chain_index: ResidentChainIndex,
    /// Per-rank explicit session-id ownership index for `DELETE /v1/sessions/{id}`.
    session_owners: SessionOwnershipIndex,
    /// Pin-safe per-rank cache of immutable whole KV blocks harvested from
    /// follower `LiveMirror`s during Narrow dual-mode serving. Remains empty
    /// and zero-cost whenever `dp_ep_narrow_lanes == 0`.
    pub(crate) peer_block_cache: crate::dual_mode::peer_block_cache::DualModePeerBlockCache,
    /// Persistent per-rank incremental block-digest cache reused across
    /// consecutive `DualModeEpochState` epochs so idle-to-active transitions
    /// avoid re-hashing every cached prefix and rebuilding `cached_blocks` /
    /// `digest_to_page`. Remains empty and zero-cost whenever dual-mode is off.
    pub(crate) dual_mode_digests: crate::dual_mode::digest_cache::DualModeDigestCache,
    /// The snapshot rows this package offers: `[lo, hi]` inclusive.
    slot_lo: i64,
    slot_hi: i64,
    /// Where the next closing snapshot writes. Advances, then wraps.
    next_slot: i64,
    /// First aliased row and each row's KV conflict range from the cache mapper.
    snapshot_row_lo: i64,
    snapshot_pages: Vec<std::ops::Range<u32>>,
    /// Snapshot rows allocated to live requests but not yet published as cache
    /// entries. Without this, the ring cursor could hand an in-flight destination
    /// to a replacement before the first request snapshotted.
    reserved_snapshots: std::collections::BTreeSet<i64>,
    /// Maps monotonic local `CachedPrefix::seq` of a Wide P2P hydrated entry
    /// to the peer source `checkpoint_id` in `DualModeWorldState` that
    /// populated it. Keying by `seq` alone (not `(slot, seq)`) stays intact
    /// across `--snapshot-overflow` slot rekeying (`rekey_slot_in_place`).
    /// When `invalidate_prefix_entry` rejects the refused row (e.g. refused
    /// `restore1`), its peer source checkpoint is retired and quarantined so
    /// subsequent retries do not re-hydrate the same broken source row.
    wide_p2p_hydrated_sources: std::collections::HashMap<u64, u64>,
    /// Per-request-slot row generation the next admission in that slot claims.
    /// Flare advances the generation of the slot it reuses, not a global
    /// counter: two fresh slots both start at 1, and only a replacement in the
    /// same slot advances that slot's epoch.
    generations: std::collections::HashMap<i64, i64>,
    /// The last epoch actually handed to a request in each physical slot.
    /// `generations` is the issuer for the next one; this map is the witness
    /// that the epoch is monotonic for its slot. The issuer takes only the
    /// physical slot, so "issued from one slot, staged into another" is not
    /// representable; the check names a future issuer that rewinds a slot's
    /// counter or bypasses `next_generation` (docs/384).
    last_admitted_epoch: std::collections::HashMap<i64, i64>,
    /// The PX1 package/session identity, boot facts and capacity. `None` when
    /// resident prefix caching is off, where no cache decision or prefix metric exists.
    prefix_boot: Option<PrefixBoot>,
    /// PX2's serving lifecycle: tickets and the truthful counters they move.
    prefix_hook: ServingPrefixHook,
    /// Default-on residency ledger: the cache decision, the store result and
    /// every eviction/park/restore this rank measured, batched into the
    /// private journal at request completion. Disabled only where no journal
    /// exists (fixtures and follower ranks).
    pub(crate) cache_events: cache_events::CacheEvents,
    /// Monotonic insertion sequence for the docs/88 LRU tie-break.
    prefix_seq: u64,
    /// Epoch the cache's activity window measures against. A checkpoint
    /// touched less than `CACHE_ACTIVE_WINDOW_MS` ago is not evicted while an
    /// older checkpoint is resident.
    cache_epoch: std::time::Instant,
    /// Ring rows the boot has handed out (store destinations, reply rows,
    /// live-lane reservations): the age clock of the row-eviction account
    /// (`ChainLink::stored_alloc`, docs/1049-reply-continue.md §3). A row
    /// allocation bumps it before the row is reserved.
    ring_alloc_clock: u64,
    /// Finished speculative turns: the second age clock of the row-eviction
    /// account (`ChainLink::stored_turns`). `publish_lane_reply` bumps it once
    /// per finished lane it looks at.
    turn_clock: u64,
    /// Exact or head rows with at least one hit that a reply-driven path
    /// released: the invariant "a reply row never displaces a prefix row that
    /// has been hit" (docs/1049-reply-continue.md §3). Every enforcement
    /// makes this impossible; the counter exists so the replay can assert the
    /// invariant per window instead of trusting the review.
    reply_row_displacements: u64,
    /// Virtual cache clock override (milliseconds since `cache_epoch`), so a
    /// CPU schedule or trace simulator can age checkpoints without sleeping.
    /// Always `None` during live GPU serving.
    cache_now_override: Option<u64>,
    /// Unused now that only the newest prefix is kept; the startup line still
    /// reports how many snapshot rows the package offers.
    /// slot ring.
    /// The package's declared page size, which decides whether a cached prefix is
    /// whole enough to restore.
    page_tokens: usize,
    /// The package's own stop ids, so `finish_reason` can tell a stop from a cap.
    eos: Vec<u32>,
    /// `--allow-ignore-eos`: accept the benchmark-only `ignore_eos`/`min_tokens`
    /// request controls. Off by default, so a client cannot suppress the
    /// package's stop ids on a normal deployment (`docs/186`).
    allow_ignore_eos: bool,
    /// The automatic exact-end chain (docs/998): checkpoint a page-aligned
    /// prompt's exact end and serve a request whose whole prompt is resident
    /// with `restore` + `resume` instead of prefilling its last page. Enabled
    /// only where the paged session cache and the signed restore/resume graphs
    /// exist; read through [`Serving::full_hit_allowed`].
    exact_resume: bool,
    /// Turn-level exact continuation (docs/998 turnover 2): restore at the
    /// exact prompt end, even inside a page, so the next turn prefills only
    /// new tokens. Requires exact resume and the renderer's `continues_marker`
    /// evidence. See [`Serving::continue_allowed`] and [`Serving::prefix_exact`].
    exact_continue: bool,
    /// Reply continuation (docs/1049-reply-continue.md): keep the decode-end
    /// reply row and normalise replayed replies. Requires the exact-continue
    /// arm and a speculative boot; read through
    /// [`Serving::reply_continue_allowed`].
    reply_continue: bool,
    /// Adaptive hit-rate probe gate for `--reply-continue` decode-end stores
    /// (`serve/reply_continue.rs`): backs off to sparse probes when consecutive
    /// reply rows go unhit (replayed traces), resetting immediately on any hit.
    reply_continue_gate: reply_continue::ReplyContinueGate,
    pub(crate) trailing_anchor_gate: cache::TrailingAnchorGate,
    /// The automatic Ember-owned overflow tier beside the package's ring
    /// (docs/1112): exact checkpoints a full ring would evict are demoted into
    /// it and reply leaves are stored into it, both on virtual rows
    /// (`serve/snapshot_overflow.rs`). `None` when this boot cannot keep reply
    /// rows or has no row to carve.
    overflow: Option<snapshot_overflow::SnapshotOverflow>,
    /// The budgeted host tier for checkpoints a pressure eviction takes
    /// (`serve/host_tier.rs`): images are parked only in proven policy
    /// eviction paths and rehydrated as fresh device placements. Empty until
    /// the first pressure event resolves host memory.
    host_tier: host_tier::HostTier,
    /// `--allow-test-requests`: accept the per-request `ember_test` object
    /// (`session_cache`, `mtp`, `greedy`). Off by default, so a deployment
    /// refuses the namespace unless the operator opted in; an accepted request
    /// changes only itself (`serve/test_requests.rs`, docs/49).
    allow_test_requests: bool,
    /// Ember-only test switch: stage `top_k = 1` on every request so the
    /// sampler is argmax. Off by default; not conformance, not implied by
    /// `temperature: 0`, and not part of the official contract.
    greedy: bool,
    /// The boot's accepted bearer tokens (`--token-hashes`): when set, every
    /// request must present one of them except the open routes, and the
    /// matched name attributes the per-token `/metrics` series. `None` leaves
    /// every route open.
    api_keys: Option<std::sync::Arc<api_keys::ApiKeys>>,
    /// Browser origins this boot answers CORS for (`--cors-origin`). Empty by
    /// default: an agent client is not a browser, and no origin is trusted
    /// until the operator names it.
    cors_origins: Vec<String>,
    /// The Anthropic Files API's bounded uploads (`POST /v1/files`), scoped to
    /// the credential that sent each file. Empty until a client uploads.
    files: std::sync::Arc<files::FileStore>,
    continuations: std::sync::Arc<continuations::ContinuationStore>,
    /// Continue a cached prefix instead of prefilling every request. This
    /// selects the legacy single-entry path; the default boot uses the
    /// block-chain session cache, whose GPU record found cached answers
    /// identical to cold (`david/ember#369`).
    prefix_cache: bool,
    /// Use the block-chain index to choose the longest resident span. Enabled
    /// with the automatic session cache; false for the legacy single-entry
    /// path and the deterministic diagnostic boot.
    session_cache: bool,
    /// Build the publisher's own ladder (two-chunk prefill, then speculative steps)
    /// instead of one prefill and `decode1` steps.
    mtp: bool,
    /// The usable speculative catalog, or `None` for an MTP-declared package
    /// with no speculative graphs (which falls back to the dense ladder). An
    /// incomplete or malformed catalog refuses boot instead.
    mtp_catalog: Option<crate::mtp_serve::SpeculativeCatalog>,
    /// Embedded `narrow-*` (`TP-Attention + EP-MoE`) speculative catalog for
    /// dual-mode DP-EP packages (`parallelism.supports_narrow_mode()`); `None`
    /// on pure-TP and wide-only DP-EP packages.
    narrow_mtp_catalog: Option<crate::mtp_serve::SpeculativeCatalog>,
    /// Embedded `cp{G}_*` sharded-KV decode speculative catalog for
    /// `--dp-ep-cp-sharded-kv-decode` packages (`parallelism.supports_cp_sharded_kv_decode()`);
    /// `None` on packages without CP sharded-KV decode.
    cp_decode_mtp_catalog: Option<crate::mtp_serve::SpeculativeCatalog>,
    /// Embedded `narrow-*` multi-request packed prefill candidates (`None`/empty
    /// on pure-TP and wide-only DP-EP packages).
    #[allow(dead_code)]
    narrow_prefill_batches: Vec<crate::prefill_batch::BatchGraph>,
    /// Per-round draft limit, adaptive prefix selection, verification budget
    /// and survival exponent. Resolved once against the captured catalog.
    mtp_policy: crate::mtp_serve::VerificationPolicy,
    /// Boot limit for masked admissions, measured arm windows, receipt seeds
    /// and force-dense override. Above the limit multi-lane admissions use
    /// the control arm, even if a smaller cohort previously kept sidecars.
    mtp_costs: crate::mtp_serve::DenseFallbackPolicy,
    /// Acceptance observed by the most recent committed speculative round,
    /// shared with admissions that have no sidecar history of their own.
    mtp_acceptance: crate::mtp_serve::AcceptanceEstimate,
    /// The installed world round table. Every launch decision reads this copy:
    /// the one-lane width choice prices a captured shape by the served rate of
    /// its fresh window (`sum tokens / sum micros`, at least
    /// `ROUND_COST_MIN_SAMPLES` rounds), and the board installs rank 0's
    /// report into it at every step plan. A rank that has not observed a round
    /// therefore plans exactly what the leader broadcast.
    mtp_round_costs: crate::mtp_serve::RoundCosts,
    /// The previous boot's one-lane dense window, carried beside the package
    /// receipt and keyed by the signed package and the card. The leader writes
    /// it from the same window the arm prices; every boot it seeds
    /// `mtp_costs.dense[1]` so the first one-lane request is the speculative
    /// probe instead of a dense calibration request. `None` when the boot has
    /// no receipt path.
    mtp_calibration: Option<crate::mtp_calibration::Store>,
    /// The leader's live round table: the samples it has observed since the
    /// last board broadcast. Only rank 0 feeds it (`record_serial_spec_round`)
    /// and only rank 0's step report carries it. A launch decision must never
    /// read it directly — that table is ahead of the world between two boards,
    /// which is the wave-2 launch-gate identity mismatch of #739; read
    /// [`Self::mtp_round_costs`] instead, or take the round the step plan
    /// names.
    measured_round_costs: crate::mtp_serve::RoundCosts,
    /// The speculative round the world plan names for the next boundary. The
    /// leader chose the graph, width and lengths from its own live table; the
    /// plan carries the decision, so every rank stages exactly that round
    /// instead of re-deriving a rung from a rank-local table. `None` keeps the
    /// post-sync order for the step.
    spec_round: Option<crate::mtp_serve::RoundPlan>,
    /// The complete wide-boundary partition (at or above the boot's
    /// wide-planning floor: [`crate::serve::mtp::COHORT_PLAN_MIN_LANES`] under
    /// the default cap, or
    /// [`crate::serve::mtp::WIDE_COHORT_PLAN_MIN_LANES`] when
    /// the verified wide graph family raised it) the world plan named for the next
    /// decode step. Every rank executes this carried decision verbatim; the
    /// field is consumed by one decode step (and cleared on a wave change), so
    /// no second step re-runs a round priced for an earlier boundary state.
    wide_round: Option<std::sync::Arc<CohortPlan>>,
    /// The world-voted historical narrow round (two to four lanes under both
    /// the wide family and the default cap; five to seven are above the
    /// four-lane default cap, where they run the dense control), carried
    /// verbatim and executed in place with every live lane. Separate from
    /// `wide_round` so the #841 `priced` marker keeps its meaning.
    legacy_round: Option<std::sync::Arc<crate::serve::LegacyRound>>,
    /// This boundary's plan asked for one fallback plan round after its
    /// joiners/retirements. The flag is a world plan fact; every rank enters
    /// the round at the same board key.
    fallback_round: bool,
    /// Leader-only CPU projection for (generation, step); never authorizes a launch.
    projected_wide: Option<(u64, u64, std::sync::Arc<CohortPlan>)>,
    /// Counts the graphs `ensure_built` has actually built or instantiated.
    /// A timed round snapshots it; any increase means the round paid a
    /// one-time capture, so neither the arm's rate windows nor the shape's
    /// round-cost median may price it (`RoundKind`).
    graph_builds: u64,
    /// The population prior a new lane's per-depth forecast starts from. A
    /// completed `proposal_confidence` frame moves it by 1/64 per depth.
    mtp_forecast_prior: Vec<f32>,
    /// Whether a committed packed round's `proposal_confidence` frame has
    /// moved [`Self::mtp_forecast_prior`]. Until then a multi-lane cohort
    /// starts from [`crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR`], the
    /// recorded agent-text acceptance, instead of the one-lane prose prior.
    mtp_forecast_observed: bool,
    /// Whether the verified package declares the ABI-6 `proposal_confidence`
    /// output. When true, a committed round updates the lane forecast from it;
    /// otherwise the forecast learns from offered/accepted.
    mtp_confidence: bool,
    /// Whether two-phase split depth-by-confidence (`packed-proposal` ->
    /// `proposal_confidence` -> `packed-verify`) is active for this boot.
    /// Automatically enabled on packages declaring a verified split family and
    /// `proposal_confidence`. Always false on fused-only packages.
    mtp_split_enabled: bool,
    packed_masks: Option<mtp::packed_mask::PackedMasks>,
    /// Per-rank front wave-delivery tracker, wired by `serve::run` so DP-EP
    /// mid-wave joins forget their synthetic wave ids when consumed or purged.
    pub(in crate::serve) wave_delivery: Option<std::sync::Arc<admission::WaveDelivery>>,
    /// Online causal Dinkelbach depth controller choosing each split round's
    /// `packed-verify` width `P_t` from round `t`'s own draft confidence.
    mtp_split_depth: crate::mtp_serve::split_depth::SplitDepthController,
    /// Per-round split timing and selection metadata captured during
    /// `stage_split_spec_wave` and folded back on commit.
    last_split_round: Option<mtp::split_stage::SplitRoundTelemetry>,
    crowded_pricing: Option<Box<crate::mtp_serve::crowded::Pricing>>,
    /// The last speculative round's host phase split, for the round trace and
    /// the step profile. The serving loop is single-threaded; these are reset
    /// by every launch. `spec_launch_us` and `spec_gate_us` are the launch
    /// submission and the world launch-gate wait inside it; `spec_build_us` is
    /// the graph lookup/build, timed separately from `spec_stage_us` (the
    /// grouped arm subtracts it out; the staged arm measures it after the
    /// frame).
    spec_stage_us: u64,
    spec_sync_us: u64,
    spec_read_us: u64,
    spec_build_us: u64,
    spec_launch_us: u64,
    spec_gate_us: u64,
    /// The grouped/wide round's H2D enqueue span inside `spec_stage_us`: the
    /// pinned pack and its merged copies, or the pageable fallback.
    spec_upload_us: u64,
    /// The grouped/wide round's H2D staging counts from the same span: the
    /// arena's merged copies and resident skips, or the pageable copies.
    spec_upload_counts: mtp::wave_upload::UploadCounts,
    /// The grouped/wide wave's pinned H2D staging: one locked batch per round,
    /// its merged copies enqueued once, reused only after a proved stream
    /// sync. Lazily locked; `None` keeps the pageable copies.
    wave_upload: mtp::wave_upload::WaveUpload,
    /// Persistent write-combined pinned host staging for SA tail Phase-2 H2D
    /// uploads (`sa_extension_drafts`, `sa_extension_lengths`,
    /// `speculative_prefix_limits`), avoiding driver pageable bounce copies.
    sa_upload: mtp::split_stage::sa_pinned_upload::PinnedSaStaging,
    /// The MTP prefill and reply-snapshot path's persistent pinned H2D staging
    /// arena: allocated once per boot and reused across turns once the launch's
    /// serving-stream drain proves the copies consumed.
    prefill_upload: mtp::wave_upload::WaveUpload,
    /// Alternate pinned H2D staging bank swapped with `prefill_upload` during
    /// depth-2 event-fenced multi-chunk prefill pipelining so chunk `k + 1`
    /// packs into idle host memory while chunk `k`'s copies and graph execute
    /// on the serving stream. Lazily allocated on the first pipelined chunk
    /// (zero allocation on single-chunk prompts or `--deterministic`).
    prefill_upload_alt: mtp::wave_upload::WaveUpload,
    local_state_burst: dp_ep_wave::local_rungs::LocalStateBurstArena,
    /// Device-resident shadow of whitelisted host-written-only speculative
    /// wave control buffers (`sampling_grammar_mask`, `page_tables`, copy
    /// no-proposal rows, etc.). Invalidated before every non-wave staging
    /// write or error.
    wave_resident: mtp::wave_upload::WaveResident,
    /// The host's reaction lag on the device clock (`end` -> wake) for the
    /// last speculative round, when its event pair was armed and readable.
    spec_wake_us: Option<u64>,
    /// The last step-plan rendezvous's split, in microseconds: submission to
    /// the last rank's arrival, and that arrival to this rank's wake. Zero on
    /// a single-rank boot. The next speculative round's step record reports it.
    plan_board_wait_us: u64,
    plan_board_wake_us: u64,
    /// The last boundary `submit_step_plan` wall, in microseconds, when the
    /// step log is on (zero otherwise). The next speculative round's step
    /// record reports it as `boundary_plan_us`.
    boundary_plan_us: u64,
    /// The wall of the window board that decided the installed plan; zero
    /// when the boundary board decided it.
    window_plan_us: u64,
    /// Window boards that agreed nothing usable and were discarded, on this
    /// rank; every rank counts the same discards.
    window_discards: u64,
    /// The wide wave's window-built successor frame and its batch probe
    /// verdicts.
    wide_stage: crate::serve::mtp::wide_successor::WideStage,
    /// The last speculative round's observed device end. The next round
    /// measures the idle window it inherited from it (`idle_us`), the same way
    /// a dense step's gap is priced. `None` before a wave's first round, after
    /// a fence, and after a wave end.
    spec_ready_at: Option<std::time::Instant>,
    /// The last launched round's idle split, for the round trace. The serving
    /// loop is single-threaded; every launch overwrites it.
    spec_idle: IdleWindow,
    /// The publication thread that fans a round's batch out to the lanes'
    /// writers. It starts with the first batch.
    round_publisher: round_publisher::RoundPublisher,
    /// The per-world-round line's state (`EMBER_TRACE_ROUND`, or
    /// `EMBER_TRACE_BATCH`). `None` keeps every round seam at one `if let`.
    round_trace: Option<WorldRoundTrace>,
    /// The default-on per-round generation journal (`serve/journal.rs` kind
    /// `round`): one buffered row per committed lane-round plus one launch
    /// sample per measured graph. Inert without a journal handle.
    round_journal: RoundJournal,
    /// The untraced per-minute census (always on on rank 0). Separate from the
    /// trace: the trace formats every round, this accumulates one small bucket
    /// per launch and prints once a minute.
    census: Option<RoundCensus>,
    /// The open world round's split inputs: live lanes at the start, whether
    /// any of them runs speculatively, and the one-lane frame decision
    /// (`queued`, serial reason) noted at the launch seam.
    round_lanes: usize,
    round_spec: bool,
    round_prepared: Option<(bool, Option<QueueRefusal>)>,
    /// The always-on `ember_planner_*` summary (rank 0 only). It uses the same
    /// round and launch seams as the census; a follower is `None` and emits no
    /// planner series.
    planner_summary: Option<PlannerSummary>,
    /// A dense launch's graph, real rows and padded rows by its submission
    /// sequence, for the round trace only. A prefetched successor commits one
    /// step after it launched, so the drain reads the launch it actually
    /// waited on, not the current step's graph choice.
    dense_launch_graphs: std::collections::BTreeMap<i64, DenseLaunchTrace>,
    /// The next step's plan, submitted by a speculative round while the device
    /// held it. The next boundary installs it without a second rendezvous.
    prepared_step_plan: Option<PreparedStepPlan>,
    /// The successor round whose frame, H2D copies and Engram ticket were
    /// staged during the current round's device window. `Some` means the next
    /// speculative step launches it without building a frame.
    spec_staged: Option<StagedSpecRound>,
    /// Successors a demotion fenced. Their H2D copies were already enqueued
    /// on the staging stream, so the serving stream waits for the staging
    /// event (a device-order fence) and the host source bytes stay here until
    /// `event_query` proves the copies consumed them. The host never blocks
    /// on the staging stream.
    spec_fenced: Vec<StagedSpecRound>,
    /// The host-blocking device calls the current speculative step made. Reset
    /// when a wave step chooses its arm; the staged path's steady round must
    /// leave `staging_event_syncs` at zero.
    spec_boundary_waits: SpecBoundaryWaits,
    /// Exactly one speculative round may be in flight: set at launch, cleared
    /// by the sync. A second launch while it is set is the window's old
    /// same-exec block and is refused before it reaches the driver.
    spec_inflight: bool,
    /// The round on the stream whose completion table has not been read yet.
    spec_inflight_round: Option<StagedSpecRound>,
    /// The round launched behind `spec_inflight_round`, the second executables
    /// it alternates onto, and what its read needs.
    spec_queue: queued::QueuedSpec,
    /// The pinned copy of the `request_pending_token` page every speculative
    /// commit reads its pending words from (`session::read_pending_words`).
    /// Allocated on the first read and kept for the process.
    pending_page: Option<ember_cuda::Pinned>,
    /// The grouped wave's readbacks, enqueued behind its launch before the
    /// wait (`mtp::WaveAhead`). Its arenas are kept for the process.
    wave_ahead: mtp::WaveAhead,
    /// Dedicated narrow-decode completion-header read-ahead slab, isolated from
    /// `wave_ahead` so narrow decode settles owner headers behind the cohort
    /// graph's single `stream_sync` without a second round-trip sync.
    narrow_header_ahead: crate::session::readback::NarrowHeaderAhead,
    /// Scratch stream for the successor's H2D copies, gated on the current
    /// round's completion event so the copies cannot race its reads. Created
    /// at boot before the KV pool claims remaining VRAM and kept for the process.
    spec_upload_stream: Option<u64>,
    /// Event recorded after the current launch; the upload stream waits on it.
    spec_consumer_event: Option<u64>,
    /// Event recorded after the successor's copies; the serving stream waits on
    /// it before the successor's launch.
    spec_upload_event: Option<u64>,
    /// Persistent P2P copy stream for dual-mode Narrow/CP4 mirroring, created
    /// at boot before the KV pool claims remaining VRAM so Wide->Narrow epoch
    /// transitions never fail `cuStreamCreate: out of memory`.
    dual_mode_p2p_stream: Option<u64>,
    /// Persistent completion event for Phase-1 dual-mode P2P copies on
    /// `dual_mode_p2p_stream`, created at boot and reused across epochs.
    dual_mode_phase1_event: Option<u64>,
    /// In-flight asynchronous (`PeerTransferSync::RecordEvent`) Wide P2P prefix
    /// hydration slot executing on `dual_mode_p2p_stream` across active waves.
    wide_p2p_async: dp_ep_wave::AsyncWideHydrationSlot,
    /// Owner-rank lifetime hold protecting Phase-1 source KV pages against
    /// early lane retirement, strict clear, or cache eviction while peers'
    /// `p2p_stream`s are still reading them over PCIe BAR1.
    phase1_source_hold: Phase1SourceHold,
    /// The boot's three-build verdict per captured graph. `None` means the
    /// probe could not stage the graph and the post-sync order is kept.
    spec_frame_probe: std::collections::BTreeMap<String, Option<SpecFrameOutcome>>,
    /// The next boundary step the in-flight round prepares, and the page
    /// decision its report must carry. `None` disables the lookahead for this
    /// step (a joining lane, a wave end, or a test seam).
    spec_next_step: Option<u64>,
    spec_next_pool: std::collections::BTreeSet<i64>,
    /// Counters the recorded-round test reads: a board rendezvous that ran
    /// while the device held a round, a frame built after the sync, and the
    /// post-sync readback/launch calls.
    spec_boundary_prepares: u64,
    /// The current round's post-sync window: one read, one commit, one launch.
    spec_post_sync_tail: PostSyncTail,
    /// Whether the boundary installed the plan the last round prepared. A
    /// staged successor is only valid under that plan; a boundary that took a
    /// fresh round for a joiner or a changed page set must not launch it.
    spec_prepared_step_used: bool,
    /// When the last round's sync returned, so the next launch's `pre_us` is
    /// the post-sync host window it actually inherited.
    spec_post_sync_start: Option<std::time::Instant>,
    spec_frames_built_during_flight: u64,
    spec_frames_built_after_sync: u64,
    spec_post_sync_reads: u64,
    spec_post_sync_launches: u64,
    /// Where the first prefill chunk ends under `--mtp`.
    prefill_split: usize,
    /// How many requests may decode together (`--max-batch`).
    max_batch: usize,
    /// Per-launch step costs for the default `cover` wave: the receipts' seed
    /// table (decode_cover.rs), so every rank prices the same cohort
    /// identically.
    decode_costs: crate::decode_cover::CoverCosts,
    /// Diagnostic `--deterministic`: canonical request order, no mid-wave join,
    /// no dense lookahead. Boot zeroing and the cache/MTP/prefill overrides are
    /// applied in `serve()`, so this field is only what the per-wave path reads.
    deterministic: bool,
    /// Diagnostic `--diagnostic-forced-decode`: `/v1/completions` may run a
    /// fixed token sequence and return its per-step top-k. Off by default.
    diagnostic_forced_decode: bool,
    /// Rows one request owns in the state pool, and the stride between lanes:
    /// `state_slot = 1 + slot * state_block_rows`. One on the dense and ABI-4
    /// paths; Flare's catalogue-wide `execution_rows` on an ABI-6 boot (eight
    /// for DSV41's packed family). Every lane of such a boot —
    /// speculative or dense — uses this one numbering, so a dense joiner can
    /// never land inside a live speculative lane's block (review 373).
    state_block_rows: i64,
    /// Opt-in per-step timeline (`EMBER_PROFILE_STEPS`): plan / staging / build
    /// / launch / drain / readback for each decode step, one JSON line per rank.
    /// `None` unless the variable names a file (profile.rs).
    step_log: Option<crate::profile::StepLog>,
    /// Sampled device timeline (`EMBER_STEP_TIMELINE=N`): when set, overrides
    /// the default per-step `/metrics` recording with a stride of `N` steps
    /// and enables the post-wait wake probe (`step_timeline.rs`).
    step_timeline: Option<crate::step_timeline::StepTimeline>,
    /// Shared gap flag for always-on per-step device timeline recording when
    /// `step_timeline` is `None`. Set whenever an armed launch is dropped
    /// without draining, an event pair is unreadable, or an uninstrumented
    /// collective (such as a DP-EP zero-live graph) runs on `self.stream`, so
    /// the next step reports `idle_ns: None` rather than spanning unobserved
    /// GPU work.
    timeline_gap: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Host instant when the previous DP-EP active step finished (or a wave
    /// began), consumed right before launching the next Wide/Narrow GPU step
    /// to observe `ember_step_stall_us`. Cleared across idle `WaitJoin`/`Done`.
    dp_ep_step_boundary_started: Option<std::time::Instant>,
    /// The CUDA events the launch currently being staged will record, as
    /// `(begin, end)`. `launch` is `&self`, so the handles ride a `Cell`
    /// instead of a parameter on every launch path; it is set only while a
    /// dense step is launching and cleared immediately after.
    timeline_launch: std::cell::Cell<Option<(u64, u64)>>,
    /// Nanoseconds the in-progress launch spent at the world launch gate.
    timeline_gate_ns: std::cell::Cell<u64>,
    /// Whether both timeline events were recorded for the in-progress launch.
    timeline_events_ok: std::cell::Cell<bool>,
    /// The previous drained step's timeline end event. Kept alive so the next
    /// sample can read the device idle gap; replaced at every drain, and never
    /// set when the timeline is off.
    retired_timeline_end: Option<DenseEvent>,
    /// Reusable begin/end handles for the always-on speculative launch
    /// bracket. `None` until the first arm on a device boot; a completed
    /// speculative round returns both freed handles here, so only the first
    /// two rounds create timing events.
    spec_timeline_event_pool: Option<Rc<TimelineEventPool>>,
    /// The always-on per-shape device/wall account (`device_perf`). Kept on
    /// `Serving`, not `Metrics`, because a continuous step moves the metrics
    /// out and the round closes inside that window.
    perf: DevicePerf,
    /// The speculative launch whose device window is read but whose host
    /// round span is priced at the commit.
    pending_perf: Option<PendingPerf>,
    /// Reusable CUDA timeline events (capped at 8) for prefill and dense
    /// timing brackets (distinct from the speculative decode bracket).
    event_pool: Vec<DenseEvent>,
    /// Reusable pinned upload arenas (capped at 2: current + prefetched launch)
    /// for batched dense decode HtoD staging.
    dense_upload_arenas: Vec<crate::session::RoundUploadArena>,
    /// Whether locking a dense upload arena failed, avoiding per-step retries.
    dense_upload_arena_failed: bool,
    /// Resident device-buffer shadow + scratch buffers for batched dense decode
    /// HtoD staging (elides unchanged whitelisted control & grammar rows and
    /// coalesces contiguous VA runs).
    dense_resident: dense::DenseResident,
    /// Shared zero fill for dense decode length-only writes, grown on demand.
    dense_zero_buf: Vec<u8>,
    /// Single cached all-ones (`0xFF`) unconstrained grammar mask row reused
    /// across all unconstrained dense lanes (eliminates up to 517 KiB/step of
    /// per-lane `Vec<u8>` allocations at C32).
    dense_disabled_grammar_mask: Vec<u8>,
    /// Persistent locked upload arena reused across direct `run_mtp` requests.
    mtp_upload_arena: Option<crate::session::RoundUploadArena>,
    /// Whether locking `mtp_upload_arena` failed.
    mtp_upload_arena_failed: bool,
    /// Persistent pinned staging state reused across `run_contract` launches.
    contract_stage: staging::PrefillStage,
    /// Cached boot-time environment flags so hot decode rounds never invoke
    /// `std::env::var`.
    trace_tokens: bool,
    trace_batch: bool,
    /// Dense launches whose completed rows have not been drained yet, with the
    /// host instant their round began. Bounded like the in-flight set (at most
    /// a current step and its prefetched successor).
    dense_launch_started: Vec<(i64, std::time::Instant)>,
    /// The graph a decode step runs, resolved once from the ladder: a batch stages
    /// `decode_graph` for every live lane.
    decode_graph: Option<String>,
    /// Cached `Arc<str>` matching `decode_graph` so `dense_step_graph` returns
    /// an O(1) ref-counted handle without allocating a `String` per step.
    decode_graph_arc: Option<std::sync::Arc<str>>,
    /// Cached `Arc<str>` for the steady-state `StepReport::prefetch_graph`.
    cached_prefetch_graph: Option<std::sync::Arc<str>>,
    /// Leader-only steady-state single-group `StepReport::cover` cache `(width, cover)`
    /// avoiding per-step `CoverGroup` and slot `Vec` allocations.
    cached_single_cover: Option<(
        usize,
        crate::launch_plan::SharedSlice<crate::launch_plan::CoverGroup>,
    )>,
    /// The dense launch whose rows have not been committed yet. `Some` means its
    /// graph is on the stream and the next `decode_step` must drain it before any
    /// other decode launch.
    dense_inflight: Option<DenseInflight>,
    /// Launches a stop abandoned without proof of completion (#563).
    ///
    /// A launch that was enqueued but never proven complete may still read the
    /// host staging frames its `copy_htod_async` calls point at, so those
    /// `ember_core::Frame`s must not be freed. The rank is exiting, so the
    /// disposition is to leak the record: [`Drop for Serving`] forgets this list
    /// and any armed `dense_inflight` instead of dropping them, and
    /// `PagePool::freeze` keeps the rows' pages from being re-leased.
    retired_launches: Vec<DenseInflight>,
    /// Whether a stop abandoned such a launch, which makes this rank stop
    /// recycling *anything* device-touching: every page clear or lease release
    /// fences the serving stream (`KvClearDevice::fence_stream` is
    /// `cuStreamSynchronize`), and that stream is exactly the one the abandoned
    /// launch may still be inside. Set with the pool freeze; never cleared.
    abandoned_launch: bool,
    /// Whether this rank is returning from the SIGINT stop branch, so
    /// [`Drop for Serving`] must not run any device teardown (#563 follow-up).
    ///
    /// After `[  STOP  ] Rank.` the only work left in the rank thread is the
    /// field drops. `Drop for Cuda` is `cuCtxDestroy_v2` over a context that
    /// holds the package's whole virtual mapping, every module and every built
    /// graph exec; `Drop for MailboxDelivery` joins its mailbox workers and
    /// frees pinned staging planes. Neither has a timeout, and a rank inside
    /// the driver call keeps `_exit` from completing. The store is reclaimed by
    /// the process exit, so the stop leaks both owners instead.
    ///
    /// [`Drop for Serving`]: Serving
    stop_disposition: bool,
    /// The batch shape every launch in this wave must carry at the world gate.
    /// `None` on the single path, where the gate's unshaped fingerprint matches
    /// every other single-path rank. A batched wave sets this only after its
    /// admission vote, so a rank that admitted a different set can never pair
    /// its launches with a peer's.
    launch_fingerprint: Option<BatchFingerprint>,
    /// World-agreed `LaunchGate` graph label override used only by heterogeneous
    /// DP4-EP4 steps (`ep_hetero_recv_tokens > 0`), where each rank launches its
    /// own compatible local graph while all ranks synchronize at `LaunchGate` on
    /// the identical world-step label and fingerprint. `None` on all homogeneous
    /// steps (TP4 and standard DP4-EP4).
    launch_gate_graph: Option<String>,
    /// The world's request window in KV pages: the minimum page count over
    /// every rank. Admission uses this, not this rank's own backing, so every
    /// rank makes the same fit decision.
    world_pages: Option<u64>,
    /// The plan every rank executes for the current step. `None` outside a
    /// batch wave (the single path has no world and keeps its local ladder).
    current_plan: Option<std::sync::Arc<crate::launch_plan::StepPlan>>,
    /// Slots whose prefill the current plan actually priced. Only a wave-start
    /// plan is submitted before the prefills it prices, and it names them; a
    /// boundary report is submitted after a joiner's prefill and prices none.
    /// Membership, not `plan.lanes`, therefore decides whether the plan's arm
    /// may be used: a slot reused by a new request on a previous plan must not
    /// inherit that request's arm (`docs/440` §1.3).
    planned_prefill_slots: std::collections::BTreeSet<i64>,
    /// Joining lanes whose admission work (parse/render/match/chain/validate,
    /// lease, staging and first-rung frame/copy) was done while the previous
    /// step ran. The world admission board still decides membership; the
    /// boundary commits an entry only when it names the entry's key.
    prepared_joins: Vec<PreparedJoin>,
    /// `join_preadmit` (default on for a multi-rank continuous boot). Off
    /// leaves every join on the boundary's synchronous admission path.
    join_preadmit: bool,
    /// Set while `prefill_stage_ladder` runs for a prepared join: the ladder is
    /// staged before its first step plan, so a previous plan's slot/prefix must
    /// not constrain it.
    pre_admitting: bool,
    /// The wave (or direct-request generation) every following gated launch
    /// belongs to. `begin_wave` records it; the admission plan keys its lane
    /// report by it.
    generation: u64,
    /// The armed fault-injection skew ([`gate_skew`]); `None` on every boot
    /// without `EMBER_DEBUG_GATE_SKEW` in a `fault-injection` build.
    gate_skew: Option<gate_skew::GateSkew>,
    /// Test seam: refuse this rank's next cohort admission with this typed
    /// cause before touching a page window or snapshot row. Armed one wave at
    /// a time by `serve/tests/survive_wave.rs`; `None` on every production and
    /// ordinary test boot.
    #[cfg(test)]
    forced_admission_refusal: Option<ForcedAdmissionRefusal>,
    /// Gated entries of the current wave, counted only while `gate_skew` is
    /// armed. `begin_wave` resets it.
    gate_entries: std::cell::Cell<u64>,
    /// This rank's index in the world (0 outside one).
    rank: usize,
    /// Whether this boot is one rank of a same-process world. Set at boot from
    /// `rank_group::installed()`; a test constructs four ranks with it set so
    /// the single path's forced ladder is exercised without installing the
    /// process-global world. A single-path request carries no step plan, so
    /// under a world it is forced onto one deterministic ladder: no prefix
    /// hit, no session checkpoint, no rank-local speculative arm.
    world: bool,
    /// The world a four-rank test hands this rank. Production always uses
    /// [`crate::rank_group::installed`]; the seam exists because that install
    /// is process-wide and a four-rank test must not change another test's
    /// boot.
    #[cfg(test)]
    test_world: Option<Arc<crate::rank_group::RankWorld>>,
    /// `[  warn  ]` Prefix lines this serving wrote for a suppressed
    /// checkpoint. Production writes the process stderr; a test needs the text.
    #[cfg(test)]
    prefix_refusal_log: Vec<String>,
    /// The cohort each continuous-admission joiner was priced at. Production
    /// hands it straight to the prefill; a CPU replay stages no device launch,
    /// so this retains the value the boundary's admission actually used.
    #[cfg(test)]
    join_cohorts: Vec<usize>,
    /// The prefill turns this rank actually launched, in order. The serving
    /// tests compare it with [`crate::launch_plan::StepWork::prefill`] on every
    /// rank: the plan is the launch list, not a hint.
    #[cfg(test)]
    prefill_turns: Vec<i64>,
    /// Multi-request packed prefill launches executed by this rank:
    /// `(graph_name, physical_slots, total_packed_tokens)`.
    #[cfg(test)]
    pub(crate) packed_prefill_launches: Vec<(String, Vec<i64>, usize)>,
    /// The boundary step at which the parked single-path rows ran. `Some` on
    /// the first (and, for a wave, only) deferred drain; a test drives the
    /// real boundary loop and asserts the bound without a GPU.
    #[cfg(test)]
    deferred_drain_at: Option<u64>,
    /// Opt-in CPU decode step for a test that drives the boundary loop. Off by
    /// default: every other scripted test keeps the production settle/decode
    /// helpers it exercises.
    #[cfg(test)]
    scripted_decode: bool,
    /// The step price a scripted decode reports to the dense arm. The stub has
    /// no device clock, so a calibration test sets the same ~6.8 ms a C1 dense
    /// step takes; zero keeps every other scripted test out of the window.
    #[cfg(test)]
    scripted_dense_us: u64,
    /// The scripted step at which a child test raises one real SIGINT, so the
    /// world-less wave stop path is driven at a known step instead of racing
    /// the first client byte (#563, review 3465). Absent in production.
    #[cfg(test)]
    scripted_sigint_at_step: Option<u32>,
    /// A CPU replay has no CUDA session, so the dense-lookahead verdict cannot
    /// read the completion table's frame count or the plan's `frame_index`
    /// buffer. A test that must drive the real verdict on four ranks
    /// substitutes those two package facts as `(frames, frame_index)`; absent
    /// in production and in every GPU test, where the loaded plan is read.
    #[cfg(test)]
    test_lookahead_session: Option<(usize, bool)>,
    /// Monotonic rendezvous key for the step plan. Every rank calls the board
    /// once per step in the same order, so this counter is identical on all of
    /// them; it is not the wave's step number, which restarts per wave. The
    /// step-0 round also carries the wave's admission decision; there is no
    /// second, independently keyed board.
    plan_seq: u64,
    /// `--admission`: only a continuous world admits a new cohort into a
    /// running wave. Wave mode is the default and takes the unchanged path.
    admission_mode: crate::continuous::AdmissionMode,
    /// `--admission-prefill-chunk`: the token cap for a lane admitted from a
    /// continuous join boundary. The boot/prefill chunk of a cold prompt and
    /// the initial wave is unchanged; only a joiner's ladder is cut narrower.
    admission_prefill_chunk: usize,
    /// Whether a continuous join is pending or prefilling right now. A
    /// prefetched dense step stages the same inputs a joining lane's prefill
    /// stages, so the lookahead is refused on those boundaries (docs/324 §7).
    ///
    /// Rank-local: sampled before the blocking boundary from this rank's
    /// `joining` and the front's live counter. It may gate only a decision
    /// that is safe without agreement or that a world vote ANDs; a decision
    /// the decode-stage vote compares reads [`Self::world_join_pending`].
    admission_join_active: bool,
    /// The world's join fact for this boundary: an adopted joiner is still
    /// prefilling, or the admission decision saw an announced join it has not
    /// settled (`continuous::Decision::joins_pending`). Every rank derives it
    /// from the same decision, so the lone-lane pipelining and successor
    /// pre-fund cannot split on it (#998). Wave mode carries the local flag.
    world_join_pending: bool,
    /// The last collective boundary said a peer is decoding. A returning
    /// session's host image may then be promoted through the paced ticket:
    /// host_restore_begin here, one bounded slice per decode round, and the
    /// all-ready step plan before publication. When no peer decodes, the
    /// admission keeps the synchronous restore so C1 and a drained world are
    /// unchanged.
    host_pacing_armed: bool,
    /// Set only around one continuous join admission attempt. The prefix
    /// admission may begin the rank's one deferred host return; every other
    /// caller (wave start, single request, demotion, post-plan re-admission)
    /// keeps the synchronous/miss paths.
    host_restore_defer: bool,
    /// Set only around the post-plan re-admission of a promoted host return.
    /// The resident entry just published must be the hit; the admission must
    /// not scan the parked tier again and start a second synchronous restore.
    suppress_host_candidate: bool,
    /// Whether the package's decode graph binds a sampling or budget input that one
    /// decode launch stages once for every lane. Such a package cannot honor
    /// per-lane temperature or max_tokens in a batch, so the admission seam refuses
    /// a request that disagrees with the lanes already admitted
    /// (`docs/48-batch-mixed-settings.md`).
    decode_shared_sampling: bool,
    /// Whether the package declares any dense `decode`/`decodeN` graph. A
    /// package exported speculative-only (`ignition export --mtp-only`)
    /// declares none; every step that would have been dense then runs on the
    /// speculative catalog at width one (`docs/design/mtp-only-packages.md`).
    dense_decode: bool,
    /// `submission_sequence`, which the runtime requires positive and monotonic. A
    /// batch keeps its own counter so two lanes' launches never share a number.
    submission: i64,
    /// The cache pages this boot actually backs, whichever mapper produced them (the
    /// package's own declared planes or an arena the runtime placed). A page id past
    /// it addresses memory nobody mapped, so it bounds every request (`docs/43`).
    backed: Option<BackedPages>,
    /// Opt-in fixed KV page allocator (`--kv-pool-pages`). `None` keeps the legacy
    /// static per-lane page slices, byte-for-byte. `Some` leases prompt + answer
    /// pages per request and returns them at completion, cancellation or failure.
    kv_pool: Option<PagePool>,
    /// The memory-hygiene policy this boot selected (`--kv-hygiene`).
    hygiene: KvHygiene,
    /// Mapped KV plane geometry, used only by `strict` to clear page ids and
    /// by the opt-in warm restart to address a parked page.
    kv_planes: Vec<crate::session::KvPlane>,
    /// Opt-in cache-preserving restart: the store directory, its bound and the
    /// identity a same-package/same-binary boot must present. `None` on every
    /// default boot and on a multi-rank one.
    warm_restart: Option<WarmRestartState>,
    /// Pages cleared before a later owner's first use. The pooled path also
    /// reports this through `PagePoolStats`.
    pages_cleared_on_reuse: u64,
    /// Pages cleared when a snapshot alias was released.
    alias_pages_cleared: u64,
    /// A CUDA illegal-address error poisons the context: every later call fails, so the
    /// server can only report it. Without the flag the process stayed up, `/health` said
    /// `ok` (it never touches CUDA), the page loaded, and every request died - which reads
    /// as a hung model rather than a dead one.
    context_dead: bool,
    /// The Engram arm this boot selected (`--engram`). `full` is the captured
    /// mailbox handshake and the only conformant arm; `skip` is the explicit
    /// non-conformant no-Engram image.
    engram_mode: crate::engram_delivery::EngramMode,
    metrics: Metrics,
    /// This boot's self-test state, shared by every rank, both fronts and the
    /// driver. `None` on `--self-test off` and on unit fixtures.
    self_test: Option<std::sync::Arc<self_test::SelfTest>>,
    /// This rank's boot-self-test window: the snapshot restored when the
    /// driver has every answer, and the phase that keeps one rank from
    /// snapshotting or restoring twice. `Off` on a `--self-test off` boot and
    /// on every unit fixture.
    self_test_window: self_test::Window,
    /// The front's `/metrics` cache. `None` in a unit-test fixture; production
    /// shares one `Arc` between this serving and its poll front, so a scrape is
    /// answered without entering the dispatch loop (`docs/520`).
    metrics_snapshot: Option<std::sync::Arc<front::MetricsSnapshot>>,
    /// Prefill launches this rank executed. `ember_step_prefill_turns` reads a
    /// per-boundary delta, so a plan-owned turn and a wave's ladder both count.
    prefill_launches: u64,
    /// Online measured wall-time medians per prefill/state token bucket,
    /// populated from real device launches (empty in `--deterministic` and CPU
    /// replays) and snapshotted onto the leader's `StepReport`.
    prefill_rung_costs: crate::launch_plan::PrefillCostTracker,
    /// Prefill graph executables the boot catalogue seed uploaded to the
    /// device before `/health`. Pins that the first launch is a device hit and
    /// gives the boot receipt a count; a graph the seed left lazy is not
    /// counted and still uploads inside its first request launch.
    pub(crate) graph_uploads: u64,
    /// Kept here so a request handler needs no arguments beyond the socket. An
    /// `Arc` because a handler clones it before borrowing the session mutably.
    tokenizer: std::sync::Arc<ember_core::Tokenizer>,
    /// The last few renders' ids, so a turn re-tokenizes only its suffix
    /// (`prompt_token_cache.rs`, `docs/454-admitfast-suffix-tokenize.md`).
    /// Shared across ranks on `RankWorld` when a multi-rank world is installed.
    prompt_tokens: std::sync::Arc<std::sync::Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    raw_body_cache: std::sync::Arc<raw_body_cache::RawChatPrefixCache>,
    native_schemas: std::sync::Arc<crate::grammar_serve::NativeSchemaCache>,
    /// True when this DP-EP rank's poll front runs background request
    /// preparation ([`dp_ep_prep::DpEpPrePrepHandle`]), so local misses record
    /// a tombstone that lets late background workers skip duplicate work.
    dp_ep_pre_prep_active: bool,
    /// Ephemeral single-use resident lookup captured by a Wide P2P hydration
    /// probe immediately before `prefix_admit_inner` so a non-hydrating probe
    /// never repeats `resident_prefix_lookup` or `PromptTokenCache` locking.
    pending_resident_lookup: Option<CachedResidentLookup>,
    /// Ephemeral single-use pre-computed resident `BlockChain` built off-rank
    /// by a DP-EP background prep worker for the lane currently being admitted.
    pending_local_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
    /// Rank-local gate set on `AdmitWaitReason::VramTierBusy` so deferred joins
    /// avoid redundant per-step Wide-hydration/lookup/VMM probes until VRAM,
    /// Host-VMM, live lanes, `self.cached`, or the queue head actually changes.
    vram_busy_gate: Option<VramBusyGate>,
    /// The committed-token witness of recently finished front-stamped lanes.
    /// A continuous `Join` has no point-in-time completion-table read, so the
    /// world front compares these per-lane records instead.
    lane_witness: LaneWitnessTable,
    /// The model's own generation settings, used where the request is silent.
    model_defaults: ModelDefaults,
    built: std::collections::BTreeMap<String, u64>,
    names: Vec<String>,
    /// Set once the boot has seeded every catalogue graph, including the
    /// deferred tier, and the dispatch loop is about to serve. An
    /// [`Self::ensure_built`] miss after this is a lazy instantiation on the
    /// request path: the metrics map counts it by graph and the miss warns.
    request_ready: bool,
    /// `/health`'s catalogue-seed status: the ready bit is derived from the
    /// lazy count, so it cannot say ready while a catalogue graph is still
    /// lazy. Shared with the poll front, which answers `/health` on its own
    /// thread.
    graphs_ready: std::sync::Arc<GraphSeedStatus>,
    template: ember_core::Frame,
    stream: u64,
    /// Device-to-host stream for the dense lookahead readback. Ordered on the
    /// committed step's event so it never waits for the prefetched step.
    readback_stream: u64,
    hash_va: Option<u64>,
    /// Legacy Engram mailbox geometry resolved from immutable package metadata
    /// at boot. Both frame decode and MTP use this result, including `None`
    /// for packages served by the separate Engram catalog.
    table: Option<ember_core::PleTable>,
    /// The cached prefix, once a request has established one:
    /// (state slot, tokens cached, next snapshot destination, generation).
    cache: Option<(i64, usize, i64, i64)>,
    /// The actual tokens that prefix is made of, so a request that does not
    /// share them is served in full instead of resumed.
    prefix: Vec<u32>,
    prefix_tokens: Option<usize>,
    /// Render options carrying the package's own template style: a server that
    /// renders Qwen markers for a Gemma package answers a prompt the model has
    /// never seen.
    render: ember_core::RenderOptions,
    /// The selected executable frontend: legacy text renderer or a shipped
    /// native Jinja template, with the package's native parser. An unrecognised
    /// or absent declaration is refused by this value, never rendered ImStart.
    chat: crate::chat_frontend::ChatFrontend,
    /// Ordinal of the next profiled request (`EMBER_PROFILE`, docs/60); 0 when
    /// profiling is off and never read then.
    profile_seq: u64,
    /// A CPU test's stand-in for the device scratch: the page the drain would
    /// read and the event whose wait it would count. Absent in production.
    #[cfg(test)]
    pending_snapshot_probe: Option<(DenseEvent, Vec<i64>)>,
    /// A CPU replay substitutes these publications for the CUDA ladder. It is
    /// absent in production and in every GPU test.
    #[cfg(test)]
    scripted: Option<ScriptedRun>,
    /// The `LoadPlan` a CPU replay uses for the audio admission check, which
    /// otherwise reads the loaded session's plan.
    #[cfg(test)]
    plan_override: Option<ember_core::LoadPlan>,
    /// A CPU test can substitute an in-memory device for the strict-clear
    /// seams that would otherwise go through `Session::cuda`. Absent in
    /// production and in every GPU test.
    #[cfg(test)]
    clear_probe: Option<Rc<dyn crate::session::KvClearDevice>>,
    /// A CPU test's host model of the state pool and the overflow tier's
    /// buffer: it sees every `overflow_copy`, so the battery can check the
    /// bytes a demotion moves and a restore stages. Absent in production.
    #[cfg(test)]
    row_copy_probe: Option<Rc<dyn snapshot_overflow::RowCopyProbe>>,
}

impl Drop for Serving {
    /// Never free or fence what a stop could not prove complete (#563).
    ///
    /// A launch abandoned at a stop keeps the host staging frames its queued
    /// `copy_htod_async` calls read, so a `DenseInflight` that reached
    /// `retired_launches` (or that is still armed at exit) is *forgotten*, not
    /// dropped: the process is exiting, the CUDA context teardown reclaims the
    /// device side, and a leak is the only disposition that cannot be a
    /// use-after-free. Its Engram ledger is cleared first, without the
    /// transfer-stream waits a guard's `Drop` would run.
    ///
    /// The Engram staging planes take the same disposition: the stop form's
    /// `abort_at_stop` skipped the per-table `cuStreamSynchronize`, so a queued
    /// H2D may still read `MailboxTable.staging` and its mapped flag. A
    /// delivery that reports itself [`staging_unproven`] is therefore taken and
    /// leaked — the pinned planes and the consumer events are never freed
    /// (#563 review 3499) — but its worker threads are joined first
    /// (`MailboxDelivery::join_at_stop`): a live mailbox thread outlives
    /// `_exit(0)`, and `exit_group` waits for a gather inside an
    /// uninterruptible read with no bound the drain can see (#603).
    ///
    /// A SIGINT stop goes further and leaks both device owners whole (#563
    /// follow-up). After `[  STOP  ] Rank.` the rank's remaining work is the
    /// field drops, and the two that touch the driver have no timeout: `Drop
    /// for Cuda` is `cuCtxDestroy_v2` over the package's whole virtual
    /// mapping, every module and every built graph exec, and `Drop for
    /// MailboxDelivery` frees pinned planes and destroys events. A rank inside
    /// `cuCtxDestroy_v2` also keeps the watchdog's `_exit(130)` from
    /// completing (`exit_group` waits for the driver call), which is why the
    /// receipt's SIGINT→exit is 17–32 s while the FAIL line names 10 s. The
    /// process is exiting, so the session, the delivery and the timeline event
    /// are reclaimed by the process exit instead of dropped. The worker
    /// threads are still joined: leaking a thread is not a terminal
    /// disposition, because the kernel waits for it after the clean exit.
    ///
    /// [`staging_unproven`]: crate::engram_delivery::MailboxDelivery::staging_unproven
    fn drop(&mut self) {
        // A clean shutdown flushes the maintenance ops no request finalizer
        // owned before the journal's writer is dropped.
        self.flush_cache_maintenance();
        // Round rows are moved to the journal writer before anything device
        // owning is torn down; an explicit stop path already flushed, and this
        // covers a fixture or early return.
        self.flush_round_journal();
        // RankWorld retains the collector after the last rank returns, and a
        // drained SIGINT exits without running its destructor.
        if let Some(capture) = &self.capture {
            capture.flush();
        }
        let stopping = self.stop_disposition
            || shutdown::requested()
            || (shutdown::installed() && shutdown::stop_or_world_aborted());
        self.host_tier.release_staging(stopping);
        // A staged successor owns host bytes an asynchronous H2D on the staging
        // stream may still read, and an in-flight round owns its own. Prove
        // both streams complete before freeing them, except at a stop, where
        // the process exits and the frames are leaked like every other
        // unproven device owner.
        if stopping {
            if let Some(staged) = self.spec_staged.take() {
                std::mem::forget(staged);
            }
            for staged in std::mem::take(&mut self.spec_fenced) {
                std::mem::forget(staged);
            }
            if let Some(inflight) = self.spec_inflight_round.take() {
                std::mem::forget(inflight);
            }
        } else {
            // A fenced round's copies may still be queued on the staging
            // stream; prove its event before freeing the host bytes. This is a
            // drop, not a steady round, so the one blocking wait is allowed.
            for staged in std::mem::take(&mut self.spec_fenced) {
                if let Some(event) = staged.upload_event {
                    if self.s.session.is_some() {
                        self.spec_boundary_waits.staging_event_syncs = self
                            .spec_boundary_waits
                            .staging_event_syncs
                            .saturating_add(1);
                        let _ = self.s.cuda.event_sync(event);
                    }
                }
                drop(staged);
            }
            // Same rule for the staged successor: prove its staging event, then
            // free. `abandon_staged_spec_round` would retain the bytes for a
            // later boundary that this drop will never run.
            if let Some(mut staged) = self.spec_staged.take() {
                drop(staged.ticket.take());
                if let Some(event) = staged.upload_event {
                    if self.s.session.is_some() {
                        self.spec_boundary_waits.staging_event_syncs = self
                            .spec_boundary_waits
                            .staging_event_syncs
                            .saturating_add(1);
                        let _ = self.s.cuda.event_sync(event);
                    }
                }
                drop(staged);
            }
            if let Some(record) = self.spec_inflight_round.take() {
                if self.s.session.is_some() {
                    let _ = self.s.cuda.stream_sync(self.stream);
                }
                drop(record);
            }
        }
        self.release_queued_at_drop(stopping);
        let armed = self.dense_inflight.take();
        let retired = std::mem::take(&mut self.retired_launches);
        // The dispatch loop's stop/world-abort branch, or any drop after the
        // stop or runtime-world-abort flag was published, takes the leak. The
        // record list is forgotten below either way.
        if stopping {
            if let Some(scratch) = self.pending_page_scratch.take() {
                std::mem::forget(scratch);
            }
            // Cancel the workers, clear the ledger without a stream wait, and
            // join the workers. The join cannot outlive the bound: a worker's
            // row gather stops at its next 4 MiB chunk (`RowSource::stage_until`)
            // and one parked in `recv` sees the closed channel at once. The
            // delivery itself is still leaked, so its pinned planes and consumer
            // events are not freed under a queued H2D — but no thread outlives
            // `main`'s `_exit(0)`, where `exit_group` would wait for it with no
            // bound at all (#603 receipt c26322).
            if let Some(delivery) = self.engram_delivery.as_mut() {
                delivery.abort_at_stop();
                delivery.join_at_stop();
            }
            if let Some(event) = self.retired_timeline_end.take() {
                std::mem::forget(event);
            }
            if let Some(pool) = self.spec_timeline_event_pool.take() {
                std::mem::forget(pool);
            }
            for ev in std::mem::take(&mut self.event_pool) {
                std::mem::forget(ev);
            }
            for arena in std::mem::take(&mut self.dense_upload_arenas) {
                std::mem::forget(arena);
            }
            if let Some(arena) = self.mtp_upload_arena.take() {
                std::mem::forget(arena);
            }
            if let Some(tier) = self.overflow.take() {
                tier.forget_for_stop();
            }
            if let Some(pending) = self.pending_page.take() {
                std::mem::forget(pending);
            }
            if let Some(masks) = self.packed_masks.as_mut() {
                masks.forget_cuda_for_stop();
            }
            self.contract_stage.forget_for_stop();
            self.abort_async_reply_snapshots_for_stop();
            std::mem::forget(std::mem::take(&mut self.wave_ahead));
            std::mem::forget(std::mem::take(&mut self.wave_upload));
            std::mem::forget(std::mem::take(&mut self.prefill_upload));
            std::mem::forget(std::mem::take(&mut self.prefill_upload_alt));
            std::mem::forget(std::mem::take(&mut self.local_state_burst));
            std::mem::forget(std::mem::take(&mut self.wide_stage));
            if let Some(delivery) = self.engram_delivery.take() {
                std::mem::forget(delivery);
            }
            self.abort_async_wide_peer_hydration_for_stop();
            self.s.forget_for_stop();
            self.sa_upload.forget_for_stop();
            for record in retired {
                std::mem::forget(record);
            }
            if let Some(record) = armed {
                std::mem::forget(record);
            }
            return;
        }
        // Drain any in-flight async Wide P2P prefix hydration targeting a peer
        // BEFORE waiting on peers' pins targeting this rank (`retire_all_parked`)
        // and BEFORE dropping `self.s` (CUDA context) or `self.overflow`.
        self.drain_async_wide_peer_hydration_blocking();
        // Drain any in-flight async decode-end reply snapshot (and its queued
        // `overflow_copy`) BEFORE destroying `overflow`'s write event or
        // dropping `self.overflow` / `self.s`.
        self.drain_async_reply_snapshots_for_drop();
        // Drain every cross-rank P2P / HtoD reader pin referencing this rank's
        // physical or virtual overflow snapshot rows before `self.overflow`
        // (and its pinned host slabs / device buffer) and `self.s` drop.
        self.retire_all_parked_checkpoints_blocking();
        if self.s.session.is_some() {
            if let Some(ev) = self
                .overflow
                .as_mut()
                .and_then(crate::serve::snapshot_overflow::SnapshotOverflow::take_write_event)
            {
                let _ = self.s.cuda.event_destroy(ev);
            }
        }
        // A record here armed a ticket that will never be finished; clearing
        // the ledger is host state, done without the transfer-stream waits.
        if armed.is_some() || !retired.is_empty() {
            if let Some(delivery) = self.engram_delivery.as_mut() {
                delivery.abort_at_stop();
            }
        }
        // Read after the call above: it is one of the two ways the flag is set
        // (a launch guard's `Drop` is the other, which can leave no record
        // here at all).
        if self
            .engram_delivery
            .as_ref()
            .is_some_and(|delivery| delivery.staging_unproven())
        {
            if let Some(mut delivery) = self.engram_delivery.take() {
                // Same rule as the stop arm: the planes are leaked, the thread
                // is not. A live worker would hold this process's exit open.
                delivery.join_at_stop();
                std::mem::forget(delivery);
            }
        }
        for record in retired {
            std::mem::forget(record);
        }
        if let Some(record) = armed {
            std::mem::forget(record);
        }
    }
}

/// The identity a request's renderers mint ids and wall-clocks from.
///
/// The world front writes the identical header on every rank's copy, so all
/// ranks publish the same `{prefix}-ember-<token>` ids and the same `created`
/// second even though their clocks and arrival instants differ. A direct
/// client has no such header; [`Self::now`] then reads this process's clock at
/// each minting call site, exactly the pre-stamp contract. A single-rank boot
/// therefore stays byte-identical to the base.
///
/// The token is hexadecimal and the value is `<unix-seconds-hex>.<token-hex>`;
/// [`world_proxy`](crate::world_proxy) parses the same shape to normalise a
/// body rendered by a rank that did not honour it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RequestStamp {
    /// `Some((created, token))` only for a front-assigned header. `None` is a
    /// direct client: the clock is read per mint, at the caller's site.
    fixed: Option<(u64, String)>,
}

impl RequestStamp {
    /// The front-to-rank header. A client copy is stripped by the world front
    /// before it can reach a rank (see `world_proxy::accept_loop`).
    const HEADER: &'static str = "x-ember-request-stamp";

    fn parse(headers: &str) -> Option<Self> {
        let value = header_value(headers, Self::HEADER)?;
        let (created, token) = value.split_once('.')?;
        let created = u64::from_str_radix(created, 16).ok()?;
        // A client chooses this field. The renderers add it to `UNIX_EPOCH`,
        // and `SystemTime::add` panics on overflow, so a value that cannot be
        // a `SystemTime` is not a front identity: treat it like any other
        // malformed header and use the direct mint.
        std::time::UNIX_EPOCH.checked_add(std::time::Duration::from_secs(created))?;
        (!token.is_empty() && token.bytes().all(|b| b.is_ascii_hexdigit())).then(|| Self {
            fixed: Some((created, token.to_string())),
        })
    }

    /// The direct-client mint: this process's clock, read when the caller
    /// mints, exactly the pre-stamp contract.
    fn now() -> Self {
        Self { fixed: None }
    }

    fn from_headers(headers: &str) -> Self {
        Self::parse(headers).unwrap_or_else(Self::now)
    }

    /// The front's `(created, token)` when one was assigned; otherwise this
    /// process's clock now. One call is one clock read, so `request_id` mints
    /// its id and second from the same instant, as the base helper did.
    fn mint(&self) -> (u64, String) {
        match &self.fixed {
            Some((created, token)) => (*created, token.clone()),
            None => direct_mint(),
        }
    }

    /// The raw front-assigned header value, `<created-hex>.<token-hex>`, or
    /// `None` for a direct client. This is the world front's key for a lane's
    /// token witness.
    fn witness_key(&self) -> Option<String> {
        self.fixed
            .as_ref()
            .map(|(created, token)| format!("{created:x}.{token}"))
    }

    /// `{prefix}-ember-<token>`, the shape every renderer knows.
    fn id(&self, prefix: &str) -> String {
        format!("{prefix}-ember-{}", self.mint().1)
    }

    /// The legacy JSON grammar emits exactly one call per response.
    fn grammar_call_id(&self) -> String {
        let direct;
        let token = match &self.fixed {
            Some((_, token)) => token,
            None => {
                direct = direct_mint().1;
                &direct
            }
        };
        if token.len() <= native::MAX_TOOL_CALL_ID_LEN - "call-ember-".len() {
            format!("call-ember-{token}")
        } else {
            let mut buf = [0; native::MAX_TOOL_CALL_ID_LEN];
            native::compact_tool_call_id(token, 0, &mut buf).to_owned()
        }
    }

    /// The id plus the discovery second, minted together so every chunk agrees.
    fn request_id(&self, prefix: &str) -> (String, u64) {
        let (created, token) = self.mint();
        (format!("{prefix}-ember-{token}"), created)
    }

    /// The front's `created` second when one was assigned; otherwise this
    /// process's clock now, read at the caller's site.
    fn created(&self) -> u64 {
        match &self.fixed {
            Some((created, _)) => *created,
            None => direct_mint().0,
        }
    }

    /// The wall clock a renderer should stamp. With a front stamp it is that
    /// fixed second, so every rank publishes the same timestamp; a direct
    /// client gets `SystemTime::now()`, the base call.
    fn timestamp(&self) -> std::time::SystemTime {
        match &self.fixed {
            Some((created, _)) => std::time::UNIX_EPOCH
                .checked_add(std::time::Duration::from_secs(*created))
                .unwrap_or_else(std::time::SystemTime::now),
            None => std::time::SystemTime::now(),
        }
    }
}

#[cfg(test)]
thread_local! {
    static DIRECT_MINT_TIME: std::cell::Cell<Option<std::time::Duration>> = const { std::cell::Cell::new(None) };
}

/// The historical direct-client mint: this process's clock now.
fn direct_mint() -> (u64, String) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    #[cfg(test)]
    let now = DIRECT_MINT_TIME.get().unwrap_or(now);
    (now.as_secs(), format!("{:x}", now.as_nanos()))
}

impl Serving {
    /// Shared prep may run on a follower that owns neither collector.
    pub(crate) fn keep_batch_payload(&self) -> bool {
        match self.rank_world_ref() {
            Some(world) => world.keep_batch_payload,
            None => self.capture.is_some() || self.metrics.request_log.is_some(),
        }
    }

    /// Record this boot's one-lane dense window beside the package receipt so
    /// the next boot's first one-lane request can take the speculative arm.
    ///
    /// Only the leader writes: the record is the boot's arm decision, and a
    /// follower's wall clock is never a decision. The store writes after
    /// [`crate::mtp_calibration::MIN_SAMPLES`] steps and at most every
    /// [`crate::mtp_calibration::WRITE_INTERVAL`], so a dense probe's rounds
    /// do not each become a file write.
    fn record_mtp_calibration(&mut self) {
        if !self.is_leader() {
            return;
        }
        let Some(store) = self.mtp_calibration.as_mut() else {
            return;
        };
        let Some((tokens, micros, samples)) = self.mtp_costs.dense_totals(1) else {
            return;
        };
        store.observe(tokens, micros, samples, std::time::Instant::now());
    }

    /// Read the acceptance window after a launch's sync, when the operator asked
    /// for one. A missing env var costs nothing.
    ///
    /// The Engram delivery is passed so the dump can drain the transfer
    /// streams that a lookahead armed after the model-stream sync: its HtoD
    /// runs on a non-blocking stream, and the dump's legacy-stream copy is not
    /// ordered against it (`docs/566`).
    fn dump_logits(&mut self) -> Result<()> {
        let Some(dump) = self.logits_dump.as_mut() else {
            return Ok(());
        };
        dump.after_launch(&self.s, self.engram_delivery.as_ref())?;
        Ok(())
    }

    /// Stage one batch lane's publisher MTP ladder.
    ///
    /// This is the batch counterpart of `run_mtp`'s prefill half. It launches
    /// no rung: the step plan owns the launch list, so a joining lane can be
    /// demoted before its suffix prefill when one rank's cache missed. A wave
    /// path drains the staged ladder immediately through `prefill_step`; a
    /// continuous join leaves it in `live.mtp_prefill` and reports it to the
    /// next plan.
    ///
    /// `resume` is the **plan-owned** restore: `prefill_stage_ladder` applies
    /// the step plan's prefix to the lane's admission and passes that span
    /// here, so the publisher ladder restores the row the plan named instead of
    /// re-reading a lane field a demotion may already have moved.
    fn prepare_mtp_lane(
        &mut self,
        live: &mut Live,
        resume: crate::contract_stage::Resume,
        cohort: usize,
    ) -> Result<()> {
        if live.pages.is_empty() {
            anyhow::bail!("an MTP batch lane was admitted without a page window");
        }
        let host_stop = !host_stop::lane_host_stops(live).is_empty();
        // The publisher's prefill is the MTP lane's whole ladder. Publish it
        // as progress like a dense rung: a peer at the next boundary must not
        // read this lane's long prefill as a dead rank.
        self.note_plan_progress();
        // The prefill that establishes an MTP lane uses the same state block
        // the speculative launch reads. On an ABI-6 boot this is exactly the
        // row `live_state_slot` assigned at admission (`1 + slot * E`); the
        // explicit form also preserves the ABI-4 one-based row.
        if let Some(catalog) = self.mtp_catalog.as_ref() {
            live.state_slot =
                crate::contract_stage::speculative_state_slot(live.slot, catalog.execution_rows());
        }
        let execution_rows = self
            .mtp_catalog
            .as_ref()
            .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows);
        let state = if !live.images.is_empty() {
            let feature_slot = live.vision_feature_slot();
            anyhow::ensure!(
                feature_slot >= 0,
                "an image MTP batch lane was admitted without a leased vision feature slot"
            );
            self.stage_mtp_media_lane(
                mtp::MtpMedia {
                    images: &live.images,
                    feature_slot,
                },
                &live.ids,
                live.budget.max(1),
                resume,
                &live.pages,
                live.slot,
                live.state_slot,
                execution_rows,
                &live.sampling,
                live.eos,
                host_stop,
                cohort,
            )?
        } else {
            let store_boundary = self.mtp_request_store_boundary(
                live.ids.len(),
                live.session_boundary,
                resume.prefix_len,
                live.cache_bypass(),
                self.prefix_exact_for_budget(
                    live.exact_end_ok,
                    live.budget,
                    live.cold_reply_head || live.cold_shared_head,
                ),
            );
            if let Some(dual_state) = self.try_stage_dual_checkpoint_mtp_lane(
                live,
                resume,
                execution_rows,
                host_stop,
                store_boundary,
                cohort,
            )? {
                dual_state
            } else {
                self.stage_mtp_lane(
                    &live.ids,
                    live.budget.max(1),
                    resume,
                    &live.pages,
                    live.slot,
                    live.state_slot,
                    execution_rows,
                    &live.sampling,
                    live.eos,
                    host_stop,
                    store_boundary,
                    cohort,
                )?
            }
        };
        live.mtp_prefill = Some(Box::new(state));
        // The plan reports the rungs that have actually launched; a staged
        // ladder has launched none, so a world prefix/state disagreement can
        // still demote it.
        live.mtp_launches = 0;
        live.mtp = None;
        live.state_arm = StateArm::Speculative;
        Ok(())
    }

    /// The cohort prefill plan for this wave, or why the serial ladder is kept.
    ///
    /// This is a host decision and touches no buffer. The graph's declared
    /// `batch_capacity` is a hard bound, not a hint: a `batch_capacity: 1`
    /// prefill graph cannot take two lanes even when its token bucket is wide.
    /// The DSV41 package declares 1 for all twenty prefill graphs, so this
    /// returns `NoWidePrefill` there and the serial path runs unchanged.
    fn cohort_plan(&self, lives: &[Live]) -> Result<Plan, Refusal> {
        if self.prefill_batch == PrefillBatch::Off {
            return Err(Refusal::Ineligible("--prefill-batch off"));
        }
        if lives.is_empty() {
            return Err(Refusal::Ineligible("no live lane"));
        }
        for live in lives {
            if live.mtp.is_some() {
                return Err(Refusal::Ineligible(
                    "an MTP lane has its own speculative ladder",
                ));
            }
            if live.grammar.is_some() {
                return Err(Refusal::Ineligible("a grammar lane stages a per-lane mask"));
            }
            if live.resume.prefix_len > live.ids.len() {
                return Err(Refusal::Ineligible(
                    "a cached prefix longer than the prompt",
                ));
            }
        }
        let first = &lives[0];
        if lives.iter().any(|lane| {
            !lane.sampling.same_distribution(&first.sampling) || lane.budget != first.budget
        }) {
            return Err(Refusal::SettingsDiffer);
        }
        let widest = self
            .prefill_batches
            .iter()
            .max_by_key(|graph| graph.tokens)
            .ok_or(Refusal::NoWidePrefill)?;
        let chunk = Plan::chunk(widest, lives.len(), self.prefill_chunk as usize);
        let tokens: usize = lives
            .iter()
            .map(|lane| {
                lane.ids
                    .len()
                    .saturating_sub(lane.resume.prefix_len)
                    .min(chunk)
            })
            .sum();
        if tokens == 0 {
            return Err(Refusal::Ineligible("every lane is already prefilled"));
        }
        let graph = crate::prefill_batch::select(&self.prefill_batches, lives.len(), tokens)?;
        Ok(Plan {
            graph,
            chunk,
            tokens,
        })
    }

    /// Acquire a reusable CUDA timeline event from `event_pool`, or create one.
    pub(crate) fn acquire_event(&mut self) -> Option<DenseEvent> {
        self.event_pool
            .pop()
            .or_else(|| DenseEvent::new(self.s.cuda.clone()).ok())
    }

    /// Acquire a pair of reusable CUDA timeline events, retiring the first if
    /// creating the second fails.
    pub(crate) fn acquire_event_pair(&mut self) -> Option<(DenseEvent, DenseEvent)> {
        let begin = self.acquire_event()?;
        match self.acquire_event() {
            Some(end) => Some((begin, end)),
            None => {
                self.retire_event(begin);
                None
            }
        }
    }

    /// Return a proven-completed CUDA event to `event_pool` (capped at 8);
    /// probe or excess events are dropped normally.
    pub(crate) fn retire_event(&mut self, ev: DenseEvent) {
        if ev.is_cuda_reusable() && self.event_pool.len() < 8 {
            self.event_pool.push(ev);
        }
    }

    /// Print the one boot-time cohort decision.
    fn note_cohort(&mut self, lives: &[Live]) {
        if self.cohort_logged || self.prefill_batch == PrefillBatch::Off {
            return;
        }
        self.cohort_logged = true;
        match self.cohort_plan(lives) {
            Ok(plan) => {
                serve_out!(
                    "[ batch ] cohort prefill candidate {}: {} lane(s), {} token(s) per \
                     lane, {} packed token(s)",
                    plan.graph.name,
                    lives.len(),
                    plan.chunk,
                    plan.tokens
                );
            }
            Err(refusal) => serve_err!("[  warn  ] Prefill batch.  {}", refusal.reason()),
        }
    }
}

/// Cached process-lifetime check for `EMBER_PROFILE_PREFILL`.
#[inline]
pub(super) fn profile_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EMBER_PROFILE_PREFILL").is_ok())
}

/// Cached process-lifetime check for `EMBER_TRACE_PLAN`.
#[inline]
pub(super) fn trace_plan_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EMBER_TRACE_PLAN").is_ok())
}

/// Cached process-lifetime check for `EMBER_TRACE_LADDER`.
#[inline]
pub(super) fn trace_ladder_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EMBER_TRACE_LADDER").is_ok())
}

/// Cached process-lifetime check for `EMBER_TRACE_PLE`.
#[inline]
pub(super) fn trace_ple_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EMBER_TRACE_PLE").is_ok())
}

/// Cached process-lifetime check for `EMBER_STATE_WRITE`.
#[inline]
pub(super) fn state_write_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_STATE_WRITE").is_some())
}

/// Reset/query the executor's segment-scoped identity map for the fleet
/// recorder without exposing the serving module tree.
pub(crate) fn reset_planner_identity_state() {
    mtp::executor_ledger::reset_segment_state();
}

pub(crate) fn pending_planner_identity_count() -> usize {
    mtp::executor_ledger::pending_identity_count()
}

/// One close-time line for the fleet recorder. Operators need to distinguish
/// "no wave was sampled" from "every sample was discarded" without per-wave
/// logging.
pub(crate) fn log_planner_fleet_stats(
    rank: usize,
    stats: crate::planner_ledger::fleet::FleetStats,
) {
    serve_out!(
        "[    OK    ] Planner fleet.  rank {rank} considered={} sampled={} sealed={} published={} complete_segments={} skipped_cap={} dropped_oversize={} dropped_io={} dropped_incomplete={} ignored_untagged={} bytes={}",
        stats.considered,
        stats.sampled,
        stats.sealed,
        stats.published,
        stats.complete_segments,
        stats.skipped_cap,
        stats.dropped_oversize,
        stats.dropped_io,
        stats.dropped_incomplete,
        stats.ignored_untagged,
        stats.bytes_on_disk
    );
}

#[cfg(test)]
#[path = "agent_conformance.rs"]
mod agent_conformance;

#[cfg(test)]
mod cache_plan_bench;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::run_isolated_test;

#[cfg(test)]
mod pr38_parity_tests {
    use super::*;

    #[test]
    fn borrowed_stage_launch_block_preserves_pending_zero_and_fail_closed_va() {
        let writes = [
            ember_core::FrameWrite {
                launch: 0,
                buffer: "weights_idx".to_string(),
                offset: 0,
                alloc: None,
                data: Some(vec![1, 2, 3, 4]),
                len: 4,
                addr: 0x1000,
                synchronous: false,
                stream: None,
            },
            ember_core::FrameWrite {
                launch: 0,
                buffer: "pending_token_ids".to_string(),
                offset: 0,
                alloc: None,
                data: Some(0i64.to_le_bytes().to_vec()),
                len: 8,
                addr: 0x2000,
                synchronous: false,
                stream: None,
            },
            ember_core::FrameWrite {
                launch: 0,
                buffer: "pending_token_ids".to_string(),
                offset: 8,
                alloc: None,
                data: Some(0i32.to_le_bytes().to_vec()),
                len: 4,
                addr: 0x2008,
                synchronous: false,
                stream: None,
            },
            ember_core::FrameWrite {
                launch: 0,
                buffer: "length_only_zero".to_string(),
                offset: 0,
                alloc: None,
                data: None,
                len: 16,
                addr: 0x3000,
                synchronous: false,
                stream: None,
            },
        ];
        let refs: Vec<&ember_core::FrameWrite> = writes.iter().collect();
        let mut seen: Vec<(u64, Vec<u8>, String)> = Vec::new();
        let mut synced = 0usize;
        let counts = staging::stage_launch_block(
            &refs,
            0,
            "decode1",
            42,
            false,
            |w| Ok(w.addr),
            |va, data, label| {
                seen.push((va, data.to_vec(), label.to_string()));
                Ok(())
            },
            || {
                synced += 1;
                Ok(())
            },
        )
        .expect("stage ok");
        assert_eq!(synced, 1);
        assert_eq!(counts.calls(), 4);
        assert_eq!(counts.bytes(), 4 + 8 + 4 + 16);
        assert_eq!(seen[0], (0x1000, vec![1, 2, 3, 4], "weights_idx".into()));
        assert_eq!(
            seen[1],
            (
                0x2000,
                42i64.to_le_bytes().to_vec(),
                "pending_token_ids".into()
            )
        );
        assert_eq!(
            seen[2],
            (
                0x2008,
                42i32.to_le_bytes().to_vec(),
                "pending_token_ids".into()
            )
        );
        assert_eq!(seen[3], (0x3000, vec![0u8; 16], "length_only_zero".into()));

        // A failing VA resolution on the last write must issue zero copies.
        let mut copied = 0usize;
        let err = staging::stage_launch_block(
            &refs,
            0,
            "decode1",
            42,
            false,
            |w| {
                if w.buffer == "length_only_zero" {
                    anyhow::bail!("bad va")
                } else {
                    Ok(w.addr)
                }
            },
            |_, _, _| {
                copied += 1;
                Ok(())
            },
            || Ok(()),
        );
        assert!(err.is_err());
        assert_eq!(copied, 0);
    }

    #[test]
    fn vectored_http_writer_and_streaming_request_reader_parity() {
        // 1. write_http_with_retry under partial write_vectored + EINTR must
        //    emit byte-for-byte identical output to http_response_bytes.
        struct PartialWriter {
            out: Vec<u8>,
            step: usize,
            flushed: usize,
        }
        impl std::io::Write for PartialWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.step += 1;
                if self.step.is_multiple_of(5) {
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
                let n = buf.len().min(7);
                self.out.extend_from_slice(&buf[..n]);
                Ok(n)
            }
            fn write_vectored(&mut self, bufs: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
                self.step += 1;
                if self.step.is_multiple_of(4) {
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
                let mut budget = 13usize;
                let mut written = 0usize;
                for slice in bufs {
                    if budget == 0 {
                        break;
                    }
                    let take = slice.len().min(budget);
                    self.out.extend_from_slice(&slice[..take]);
                    written += take;
                    budget -= take;
                }
                Ok(written)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.flushed += 1;
                Ok(())
            }
        }
        for &(keep_alive, head, req_id, retry, cors) in &[
            (
                true,
                false,
                Some("rid-1"),
                Some(5u64),
                "Access-Control-Allow-Origin: *\r\n",
            ),
            (false, true, None, None, ""),
            (true, false, None, Some(0), ""),
        ] {
            let body = "{\"ok\":true,\"payload\":\"0123456789abcdef\"}";
            let expected =
                net::http_response_bytes("200 OK", body, keep_alive, head, req_id, retry, cors);
            let mut writer = PartialWriter {
                out: Vec::new(),
                step: 0,
                flushed: 0,
            };
            net::write_http_with_retry(
                &mut writer,
                "200 OK",
                body,
                keep_alive,
                head,
                req_id,
                retry,
                cors,
            )
            .expect("write ok");
            assert_eq!(writer.out, expected);
            assert_eq!(writer.flushed, 1);
        }

        // 2. RequestReader pipelined Content-Length + compacted >64 KiB chunked
        //    must preserve exact bodies, trailing pipelined requests, and wave_tag.
        let body1 = vec![b'A'; 128 * 1024 + 17];
        let body2 = b"{\"second\":2}".to_vec();
        let mut wire = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Wave-Id: 9\r\n\
             X-Ember-Wave-Lane: 3\r\nX-Ember-Wave-Lanes: 4\r\nContent-Length: {}\r\n\r\n",
            body1.len()
        )
        .into_bytes();
        wire.extend_from_slice(&body1);
        wire.extend_from_slice(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                body2.len()
            )
            .as_bytes(),
        );
        wire.extend_from_slice(&body2);

        let mut reader = front::RequestReader::new();
        let mut first = None;
        for chunk in wire.chunks(32 * 1024) {
            if let front::Progress::Complete(req) = reader.feed(chunk).unwrap() {
                first = req;
                // Keep feeding any remaining bytes for the pipelined second request.
            } else if first.is_none() {
                let tag = reader.wave_tag();
                assert!(tag.is_some(), "wave tag must stay visible mid-body");
            }
        }
        let (_, _, got1, _) = first.expect("first pipelined request");
        assert_eq!(got1, body1);
        let (_, _, got2, _) = reader
            .next_buffered()
            .unwrap()
            .expect("second pipelined request");
        assert_eq!(got2, body2);

        // Compacted >64 KiB chunked request followed by a pipelined GET.
        let piece = vec![b'Z'; 20_000];
        let mut chunked_wire =
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        for _ in 0..8 {
            chunked_wire.extend_from_slice(b"4e20\r\n");
            chunked_wire.extend_from_slice(&piece);
            chunked_wire.extend_from_slice(b"\r\n");
        }
        chunked_wire.extend_from_slice(b"0\r\n\r\nGET /health HTTP/1.1\r\n\r\n");
        let mut creader = front::RequestReader::new();
        let mut cfirst = None;
        for chunk in chunked_wire.chunks(7_777) {
            if let front::Progress::Complete(req) = creader.feed(chunk).unwrap() {
                cfirst = req;
            }
        }
        let (_, _, cbody, _) = cfirst.expect("compacted chunked body");
        assert_eq!(cbody.len(), 8 * 20_000);
        assert!(cbody.iter().all(|&b| b == b'Z'));
        let (method2, path2, _, _) = creader
            .next_buffered()
            .unwrap()
            .expect("pipelined GET after compacted chunked");
        assert_eq!(method2, "GET");
        assert_eq!(path2, "/health");
    }
}
