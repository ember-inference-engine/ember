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
#[cfg(test)]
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
use crate::session::{
    cached_slot, map_cache_and_patch, read_bytes, read_i64, read_i64s, read_pending,
    read_record_full, staging_va, BackedPages, Declared,
};
use crate::{build_graphs, Session};

pub(crate) use crate::decode_batch::DecodeStep;
pub(crate) use crate::decode_state::DecodeStateBase;
pub(crate) use crate::prefill_batch::PrefillBatch;
pub(crate) use crate::prefill_policy::PrefillPolicy;

// The bounded poll(2) front that replaces one reader thread per connection.
mod front;
// The Anthropic Files API store: upload, delete and document resolution.
mod files;
#[cfg(test)]
use self::front::old_read_http;

// The boot-time KV geometry and pool decisions.
mod kv_boot;
// The one bounded, typed SIGINT drain shared by every rank and the world front.
pub(crate) mod shutdown;
// The one publication choke point for a batch lane's client-visible bytes.
mod lane_sink;
// The SSE and completions response writers.
mod wire;
// SIM4: the four-rank CPU replay simulator (tests only).
#[cfg(test)]
pub(crate) mod sim4;
pub(crate) use self::kv_boot::*;
pub(crate) use self::lane_sink::{LaneFact, LaneReplyRoute, LaneSink};
pub(crate) use self::wire::*;

// The request front end: media normalisation and request-side validation.
mod request;

pub(crate) use self::request::*;

// The prefix cache: prefix types, selection, lineage and the page-clear helpers.
mod cache;
mod cache_admit;
mod cache_glue;
mod plan;
mod prefill;

pub(crate) use self::cache::*;
pub(crate) use self::cache_admit::*;
mod config;
pub(crate) use self::config::*;
mod waves;
pub(crate) use self::waves::*;
mod metrics;
pub(crate) use self::metrics::*;
// Opt-in host-side round timing (`EMBER_TRACE_HOST=1`).
mod host_trace;
pub(crate) use self::host_trace::*;
mod answer;
pub(crate) use self::answer::*;
mod checkpoint;
mod pages;
mod warm;
pub(crate) use self::pages::*;
mod contract;
mod ladder;
mod mtp;
pub(crate) use self::contract::*;
pub(crate) use self::mtp::{CohortKind, CohortPlan, LegacyKind, LegacyRound};
mod engram;
mod net;
pub(crate) use self::net::*;
mod wide_profile;
pub(crate) use self::wide_profile::*;
mod failure;
pub(crate) use self::failure::*;
mod admission;
pub(crate) use self::admission::*;
mod replies;
pub(crate) use self::replies::*;
mod width;
pub(crate) use self::width::*;
mod boot;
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
pub(crate) use self::stream::*;
mod wave_plan;
pub(crate) use self::wave_plan::*;
mod round_trace;
pub(crate) use self::round_trace::WorldRoundTrace;
mod continuous;
mod decode_agreement;
mod dense;
mod launch;
mod publication;
mod queued;
mod step_plan;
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

    /// Assemble one launch's host writes and stage them through
    /// [`stage_async_copies`].
    ///
    /// This is the C13 seam the production ladder calls: the pending-token
    /// substitution, the zero-filled fallback for a length-only capture, the
    /// restore probe and the single join all live here. `resolve` maps a frame
    /// write to its device VA; `copy` and `sync` drive the one copy stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_launch_block<F, G, H>(
        block: &[&ember_core::frame::FrameWrite],
        launch: usize,
        graph: &str,
        last_sample: i64,
        trace_resume: bool,
        mut resolve: F,
        copy: G,
        sync: H,
    ) -> anyhow::Result<StagedCounts>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> anyhow::Result<u64>,
        G: FnMut(u64, &[u8], &str) -> anyhow::Result<()>,
        H: FnMut() -> anyhow::Result<()>,
    {
        let mut staged = Vec::with_capacity(block.len());
        for w in block {
            let va = resolve(w)?;
            // The decode ladder stages a placeholder token; the token the
            // previous launch sampled is what the graph must consume.
            let data = if w.buffer == "pending_token_ids" && last_sample >= 0 {
                if w.len == 8 {
                    last_sample.to_le_bytes().to_vec()
                } else {
                    (last_sample as i32).to_le_bytes().to_vec()
                }
            } else {
                w.data.clone().unwrap_or_else(|| vec![0u8; w.len])
            };
            // The probe the packager asked for: on the restore launch, the rows
            // it reads, the row it writes into, and the consumption it expects.
            // A restore whose staging looks right here and answers wrongly is
            // the state it found; one with the wrong row is this code.
            if trace_resume
                && matches!(
                    w.buffer.as_str(),
                    "state_source_slots"
                        | "state_destination_slots"
                        | "state_expected_consumed"
                        | "state_operation"
                        | "request_state_rows"
                )
            {
                let words: Vec<i64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect();
                serve_err!("[ resume ] {launch} {graph:<18} {} = {words:?}", w.buffer);
            }
            staged.push((va, data, w.buffer.clone()));
        }
        stage_async_copies(&staged, copy, sync)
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
    /// that leaves a launch out gets the good row its facts imply.
    prefill_rows: Vec<(usize, i64, ember_core::completion::RecordHeader)>,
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
    digest: String,
    tokens: usize,
    usage: usize,
    /// Whether the digest is provable from the lane's published answer and
    /// counters. A dense lane with `ignore_eos`/`min_tokens` can suppress a
    /// terminal id between published tokens; that id is neither in `out` nor
    /// in `pending`, so the record is inexact and the front falls back to the
    /// body comparison.
    exact: bool,
    /// Two lanes shared one front stamp (a multi-choice request): neither
    /// record can be attributed to the front's lane, so the front falls back.
    ambiguous: bool,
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
fn cohort_witness_digest(table: &LaneWitnessTable, stamps: &[&str]) -> Option<(String, bool)> {
    let mut bytes = Vec::with_capacity(64 + stamps.len() * 64);
    bytes.extend_from_slice(b"ember-cohort-witness-v1");
    bytes.extend_from_slice(&(stamps.len() as u64).to_le_bytes());
    let mut exact = true;
    for stamp in stamps {
        let record = table.lookup(stamp)?;
        bytes.extend_from_slice(&(stamp.len() as u64).to_le_bytes());
        bytes.extend_from_slice(stamp.as_bytes());
        bytes.extend_from_slice(&(record.digest.len() as u64).to_le_bytes());
        bytes.extend_from_slice(record.digest.as_bytes());
        bytes.extend_from_slice(&(record.tokens as u64).to_le_bytes());
        bytes.extend_from_slice(&(record.usage as u64).to_le_bytes());
        bytes.push(u8::from(record.exact));
        exact &= record.exact;
    }
    Some((hex::encode(ember_core::crypto::sha256(&bytes)), exact))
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

/// One loaded package, ready to answer requests.
///
/// This is the state a server keeps between requests: the CUDA context, the
/// instantiated graphs, the protocol template and the PLE table. Everything
/// request-specific (the prompt, its frame, its generation) is built per call.
pub(crate) struct Serving {
    /// Dropped before the session: the workers, pinned staging planes and
    /// CUDA events need the context `Session` owns.
    engram_delivery: Option<crate::engram_delivery::MailboxDelivery>,
    s: SessionSlot,
    /// The package's declared generation-logprob geometry. `None` means absent
    /// (or malformed/unproven and therefore unusable), never an implicit top-K
    /// guess.
    logprob_geometry: Option<LogprobGeometry>,
    /// Why an otherwise-declared generation surface is unusable. Kept separate
    /// from `None` so a request gets the named package defect instead of the
    /// generic `logprobs_unavailable`.
    logprob_surface_error: Option<crate::logprobs_claim::SurfaceError>,
    /// The scored-prefill (prompt logprob) declaration PR emits. Detected
    /// separately so a request can name the surface and the producer gap
    /// rather than answer the generic generation-only refusal.
    prompt_logprob_surface: PromptLogprobSurface,
    /// The opt-in raw-logit window for GPU acceptance (`EMBER_SERVE_LOGITS_DUMP`).
    logits_dump: Option<crate::logprobs_live::LogitsDump>,
    /// A validated grammar capability (`Facts.f12` + trio + consumer node).
    /// `None` serves unconstrained requests only and refuses grammar requests.
    grammar: Option<crate::grammar_serve::GrammarBoot>,
    /// Staging from the package's contracts instead of a captured template.
    contract: bool,
    /// The package's declarations, parsed once at boot. Every request stages
    /// from these instead of re-reading the 8 MiB manifest tail.
    contracts: crate::contract_stage::PackageContracts,
    /// The namespace the package was keyed under: a mismatch surfaces as
    /// `InvalidTag` and reads exactly like damaged crypto.
    namespace: &'static str,
    /// The model id and context the package declares.
    model_id: String,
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
    /// The committed-header keep-alive interval (`--sse-keepalive`); zero
    /// disables it. See [`SSE_KEEPALIVE_DEFAULT_SECS`].
    sse_keepalive: std::time::Duration,
    /// The prefill chunk the boot selected; advertised on the model card.
    prefill_chunk: u64,
    /// Prefill attention policy for 512-wide full-attention layers.
    prefill_attn: PrefillAttn,
    /// Cohort prefill policy. The signed execution table is the only source of a
    /// graph's width; a `batch_capacity: 1` prefill graph is never staged with
    /// more than one lane's rows.
    prefill_batch: PrefillBatch,
    /// The package's signed prefill graphs with `batch_capacity > 1`, smallest
    /// token bucket first. Empty on every package measured so far: the DSV41
    /// catalogue declares `batch_capacity: 1` for all twenty prefill graphs
    /// so the serial ladder is the correct path.
    prefill_batches: Vec<BatchGraph>,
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
    /// Dense decode state-base policy. `shift` moves every
    /// `UnifiedDecodeKernel` state base by one row stride so compact row `r`
    /// reads state row `r + 1`, matching the one-based concat writer;
    /// `package` keeps the signed arguments (the default).
    decode_state_base: DecodeStateBase,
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
    /// gate; the default is `--audio-silence-rms`.
    audio_silence_rms: f32,
    /// Vision feature slots leased by in-flight image requests. One request owns
    /// one slot for all of its images; a text request owns none. The pool has one
    /// slot: only arena slot 0 has been measured as a publish destination, so a
    /// second slot would replace a clear refusal with a silent wrong answer until
    /// a package is measured publishing there
    /// .
    feature_slots: FeatureSlotPool,
    defaults: Defaults,
    /// Cached prefixes, most recent first. Each owns the snapshot row its closing
    /// snapshot wrote; the row is only reused once the prefix that held it has been
    /// evicted, so a restore can never read a slot a later request overwrote.
    cached: std::collections::VecDeque<CachedPrefix>,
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
    /// counter or bypasses `next_generation`.
    last_admitted_epoch: std::collections::HashMap<i64, i64>,
    /// The PX1 package/session identity, boot facts and capacity. `None` when
    /// `--prefix-cache` is off, where no cache decision or prefix metric exists.
    prefix_boot: Option<PrefixBoot>,
    /// PX2's serving lifecycle: tickets and the truthful counters they move.
    prefix_hook: ServingPrefixHook,
    /// Monotonic insertion sequence for the LRU tie-break.
    prefix_seq: u64,
    /// Epoch the cache's activity window measures against. A checkpoint
    /// touched less than `CACHE_ACTIVE_WINDOW_MS` ago is not evicted while an
    /// older checkpoint is resident.
    cache_epoch: std::time::Instant,
    /// Test-only cache clock override (milliseconds since `cache_epoch`), so a
    /// CPU schedule can age checkpoints without sleeping.
    #[cfg(test)]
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
    /// package's stop ids on a normal deployment.
    allow_ignore_eos: bool,
    /// `--allow-test-requests`: accept the per-request `ember_test` object
    /// (`session_cache`, `mtp`, `greedy`). Off by default, so a deployment
    /// refuses the namespace unless the operator opted in; an accepted request
    /// changes only itself.
    allow_test_requests: bool,
    /// Ember-only test switch: stage `top_k = 1` on every request so the
    /// sampler is argmax. Off by default; not conformance, not implied by
    /// `temperature: 0`, and not part of the official contract.
    greedy: bool,
    /// Optional bearer token: when set, every request must present it.
    api_key: Option<String>,
    /// Browser origins this boot answers CORS for (`--cors-origin`). Empty by
    /// default: an agent client is not a browser, and no origin is trusted
    /// until the operator names it.
    cors_origins: Vec<String>,
    /// The Anthropic Files API's bounded uploads (`POST /v1/files`), scoped to
    /// the credential that sent each file. Empty until a client uploads.
    files: files::FileStore,
    /// Continue a cached prefix instead of prefilling every request. Off by
    /// default. This single-entry path is only byte-verified; `--session-cache
    /// on` selects the block-chain variant, whose GPU record found cached
    /// answers identical to cold.
    prefix_cache: bool,
    /// `--session-cache on`: use the block-chain index to choose the longest
    /// resident span. Always false unless the resident path above is enabled.
    session_cache: bool,
    /// Build the publisher's own ladder (two-chunk prefill, then speculative steps)
    /// instead of one prefill and `decode1` steps.
    mtp: bool,
    /// The usable speculative catalog, or `None` for an MTP-declared package
    /// with no speculative graphs (which falls back to the dense ladder). An
    /// incomplete or malformed catalog refuses boot instead.
    mtp_catalog: Option<crate::mtp_serve::SpeculativeCatalog>,
    /// Per-round draft limit, adaptive prefix selection, verification budget
    /// and survival exponent. Resolved once against the captured catalog.
    mtp_policy: crate::mtp_serve::VerificationPolicy,
    /// Boot limit for masked admissions, measured arm windows, receipt seeds
    /// and force-dense override. Above the limit multi-lane admissions use
    /// the control arm, even if a smaller cohort previously kept sidecars.
    mtp_costs: crate::mtp_serve::DenseFallbackPolicy,
    /// The opt-in v1 measured-wide template profile, loaded only on a
    /// mask-enabled adaptive MTP boot. Its complete decision covers five to
    /// thirty-two live lanes with an explicit price at 8-32; an unpriced width
    /// or an infeasible template selects ordinary dense, never the legacy
    /// partial mask or an optimistic exploration candidate. `None` keeps the
    /// shipped mask/dense behavior byte for byte.
    mtp_wide_profile: Option<crate::serve::ActiveWideProfile>,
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
    /// which is the wave-2 launch-gate identity mismatch; read
    /// [`Self::mtp_round_costs`] instead, or take the round the step plan
    /// names.
    measured_round_costs: crate::mtp_serve::RoundCosts,
    /// Only the leader samples or prices; peers execute its voted round.
    online_wide: Option<crate::mtp_cohort::round::online::OnlineWide>,
    /// The speculative round the world plan names for the next boundary. The
    /// leader chose the graph, width and lengths from its own live table; the
    /// plan carries the decision, so every rank stages exactly that round
    /// instead of re-deriving a rung from a rank-local table. `None` keeps the
    /// post-sync order for the step.
    spec_round: Option<crate::mtp_serve::RoundPlan>,
    /// The complete wide-boundary partition (>=[`crate::serve::mtp::COHORT_PLAN_MIN_LANES`]
    /// live lanes) the world plan named for the next decode step. Every rank executes this
    /// carried decision verbatim; the field is consumed by one decode step
    /// (and cleared on a wave change), so no second step re-runs a round
    /// priced for an earlier boundary state.
    wide_round: Option<std::sync::Arc<CohortPlan>>,
    /// The world-voted `< 8`-lane historical round, carried verbatim and
    /// executed in place with every live lane. Separate from `wide_round` so
    /// the `priced` marker keeps its meaning.
    legacy_round: Option<std::sync::Arc<crate::serve::LegacyRound>>,
    /// This boundary's plan asked for one fallback plan round after its
    /// joiners/retirements. The flag is a world plan fact; every rank enters
    /// the round at the same board key.
    fallback_round: bool,
    /// The boundary's decode-step ordinal, reset when a boundary plan is
    /// submitted. It selects the fallback round for a stretch boundary's later
    /// steps; it is not a rank-local live-set sample.
    stretch_step: u64,
    /// The boundary plan's decode-step count, kept independently of
    /// `current_plan` because a fallback round installs its own (one-step)
    /// plan for the actual lanes without ending the outer stretch.
    stretch_steps: u64,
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
    /// The last speculative round's host phase split, for the round trace. The
    /// serving loop is single-threaded; these are reset by every launch.
    spec_stage_us: u64,
    spec_sync_us: u64,
    spec_read_us: u64,
    /// The last speculative round's observed device end. The next round
    /// measures the idle window it inherited from it (`idle_us`), the same way
    /// a dense step's gap is priced. `None` before a wave's first round, after
    /// a fence, and after a wave end.
    spec_ready_at: Option<std::time::Instant>,
    /// The last launched round's idle split, for the round trace. The serving
    /// loop is single-threaded; every launch overwrites it.
    spec_idle: IdleWindow,
    /// The per-world-round line's state (`EMBER_TRACE_BATCH`). `None` keeps
    /// every round seam at one `if let`.
    round_trace: Option<WorldRoundTrace>,
    /// A dense launch's graph by its submission sequence, for the round trace
    /// only. A prefetched successor commits one step after it launched, so the
    /// drain reads the name the launch recorded, not the current step's choice.
    dense_launch_graphs: std::collections::BTreeMap<i64, String>,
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
    /// Scratch stream for the successor's H2D copies, gated on the current
    /// round's completion event so the copies cannot race its reads. Created
    /// lazily and kept for the process (the context frees it).
    spec_upload_stream: Option<u64>,
    /// Event recorded after the current launch; the upload stream waits on it.
    spec_consumer_event: Option<u64>,
    /// Event recorded after the successor's copies; the serving stream waits on
    /// it before the successor's launch.
    spec_upload_event: Option<u64>,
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
    /// for DSV41's packed family), both with `--mtp` and under the
    /// `EMBER_STATE_BLOCK_ROWS=1` experiment. Every lane of such a boot —
    /// speculative or dense — uses this one numbering, so a dense joiner can
    /// never land inside a live speculative lane's block.
    state_block_rows: i64,
    /// Opt-in per-step timeline (`EMBER_PROFILE_STEPS`): plan / staging / build
    /// / launch / drain / readback for each decode step, one JSON line per rank.
    /// `None` unless the variable names a file (profile.rs).
    step_log: Option<crate::profile::StepLog>,
    /// Sampled device timeline (`EMBER_STEP_TIMELINE=N`): graph execution, the
    /// device idle gap and the launch-gate wait, one sample every Nth dense
    /// step. `None` unless the variable names a stride (step_timeline.rs).
    step_timeline: Option<crate::step_timeline::StepTimeline>,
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
    /// The graph a decode step runs, resolved once from the ladder: a batch stages
    /// `decode_graph` for every live lane.
    decode_graph: Option<String>,
    /// The dense launch whose rows have not been committed yet. `Some` means its
    /// graph is on the stream and the next `decode_step` must drain it before any
    /// other decode launch.
    dense_inflight: Option<DenseInflight>,
    /// Launches a stop abandoned without proof of completion.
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
    /// [`Drop for Serving`] must not run any device teardown.
    ///
    /// After `[ STOP ] Rank.` the only work left in the rank thread is the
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
    /// inherit that request's arm.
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
    /// `[ warn ]` Prefix lines this serving wrote for a suppressed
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
    /// the first client byte. Absent in production.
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
    /// stages, so the lookahead is refused on those boundaries.
    admission_join_active: bool,
    /// Whether the package's decode graph binds a sampling or budget input that one
    /// decode launch stages once for every lane. Such a package cannot honor
    /// per-lane temperature or max_tokens in a batch, so the admission seam refuses
    /// a request that disagrees with the lanes already admitted
    /// .
    decode_shared_sampling: bool,
    /// `submission_sequence`, which the runtime requires positive and monotonic. A
    /// batch keeps its own counter so two lanes' launches never share a number.
    submission: i64,
    /// The cache pages this boot actually backs, whichever mapper produced them (the
    /// package's own declared planes or an arena the runtime placed). A page id past
    /// it addresses memory nobody mapped, so it bounds every request.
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
    /// Opt-in persistent checkpoint tier (`--checkpoint-dir`): the bounded
    /// write-behind worker and the file lookup a memory miss reads. `None` on a
    /// default boot, an external `--rank`/`--peer` world and a boot without
    /// `--session-cache`; each rank of a same-process `--gpus` world owns one.
    checkpoint_store: Option<crate::checkpoint_store::Store>,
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
    /// The package's Engram table, built on first use: a request stages the rows the
    /// previous launch asked for, which is the handshake a replay has no reader for.
    ple: Option<ember_core::PleTable>,
    /// The Engram arm this boot selected (`--engram`). `full` is the captured
    /// mailbox handshake and the only conformant arm; `skip` is the explicit
    /// non-conformant no-Engram image.
    engram_mode: crate::engram_delivery::EngramMode,
    metrics: Metrics,
    /// The front's `/metrics` cache. `None` in a unit-test fixture; production
    /// shares one `Arc` between this serving and its poll front, so a scrape is
    /// answered without entering the dispatch loop.
    metrics_snapshot: Option<std::sync::Arc<front::MetricsSnapshot>>,
    /// Prefill launches this rank executed. `ember_step_prefill_turns` reads a
    /// per-boundary delta, so a plan-owned turn and a wave's ladder both count.
    prefill_launches: u64,
    /// Prefill graph executables the boot catalogue seed uploaded to the
    /// device before `/health`. Pins that the first launch is a device hit and
    /// gives the boot receipt a count; a graph the seed left lazy is not
    /// counted and still uploads inside its first request launch.
    pub(crate) graph_uploads: u64,
    /// Kept here so a request handler needs no arguments beyond the socket. An
    /// `Arc` because a handler clones it before borrowing the session mutably.
    tokenizer: std::sync::Arc<ember_core::Tokenizer>,
    /// The last few renders' ids, so a turn re-tokenizes only its suffix
    /// .
    /// Interior mutability because `chat_input` is handed `&Serving` and the
    /// serving loop is single-threaded; a borrow lives for one call only.
    prompt_tokens: std::cell::RefCell<crate::prompt_token_cache::PromptTokenCache>,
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
    /// The Engram/PLE table, when the package has one. A dense package has no
    /// PLE rows, and the contract path never stages them.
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
    /// Ordinal of the next profiled request; 0 when
    /// profiling is off and never read then.
    profile_seq: u64,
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
}

impl Drop for Serving {
    /// Never free or fence what a stop could not prove complete.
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
    ///  — but its worker threads are joined first
    /// (`MailboxDelivery::join_at_stop`): a live mailbox thread outlives
    /// `_exit(0)`, and `exit_group` waits for a gather inside an
    /// uninterruptible read with no bound the drain can see.
    ///
    /// A SIGINT stop goes further and leaks both device owners whole
    /// . After `[ STOP ] Rank.` the rank's remaining work is the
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
        let stopping = self.stop_disposition || shutdown::requested();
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
            // Same rule for the armed successor: prove its staging event, then
            // free. `abandon_staged_spec_round` would retain the bytes for a
            // later boundary that this drop will never run.
            if let Some(mut staged) = self.spec_staged.take() {
                drop(staged.engram.take());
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
        // The dispatch loop's stop branch, or any drop after the flag was
        // published (a wave error the stop produced), takes the leak. The
        // record list is forgotten below either way.
        if self.stop_disposition || shutdown::requested() {
            // Cancel the workers, clear the ledger without a stream wait, and
            // join the workers. The join cannot outlive the bound: a worker's
            // row gather stops at its next 4 MiB chunk (`RowSource::stage_until`)
            // and one parked in `recv` sees the closed channel at once. The
            // delivery itself is still leaked, so its pinned planes and consumer
            // events are not freed under a queued H2D — but no thread outlives
            // `main`'s `_exit(0)`, where `exit_group` would wait for it with no
            // bound at all.
            if let Some(delivery) = self.engram_delivery.as_mut() {
                delivery.abort_at_stop();
                delivery.join_at_stop();
            }
            if let Some(event) = self.retired_timeline_end.take() {
                std::mem::forget(event);
            }
            if let Some(delivery) = self.engram_delivery.take() {
                std::mem::forget(delivery);
            }
            self.s.forget_for_stop();
            for record in retired {
                std::mem::forget(record);
            }
            if let Some(record) = armed {
                std::mem::forget(record);
            }
            return;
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

/// The historical direct-client mint: this process's clock now.
fn direct_mint() -> (u64, String) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    (now.as_secs(), format!("{:x}", now.as_nanos()))
}

impl Serving {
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
    /// ordered against it.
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
        let host_stop = !stop_strings(&live.req).is_empty();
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
        let store_boundary =
            self.mtp_store_boundary(live.ids.len(), live.session_boundary, resume.prefix_len);
        let state = self.stage_mtp_lane(
            &live.ids,
            live.budget.max(1),
            resume,
            &live.pages,
            live.slot,
            live.state_slot,
            self.mtp_catalog
                .as_ref()
                .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows),
            &live.sampling,
            live.eos,
            host_stop,
            store_boundary,
            cohort,
        )?;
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

    /// Print the one boot-time cohort decision, and (under
    /// `EMBER_COHORT_DRYRUN=1`) stage the first packed frame without launching
    /// it. The dry run is how a wide-package boot can be checked before the
    /// executor is enabled; it is off by default.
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
                if std::env::var_os("EMBER_COHORT_DRYRUN").is_some() {
                    self.cohort_dryrun(lives, &plan);
                }
            }
            Err(refusal) => serve_err!("[  warn  ] Prefill batch.  {}", refusal.reason()),
        }
    }

    /// Stage one packed cohort frame and report it, without a launch. The frame
    /// is dropped; the serial ladder still runs. This exercises the stager's
    /// capacity checks against a real package before any device change.
    fn cohort_dryrun(&self, lives: &[Live], plan: &Plan) {
        let mut lanes = Vec::with_capacity(lives.len());
        let mut sample = Vec::with_capacity(lives.len());
        for live in lives {
            let start = live.resume.prefix_len.min(live.ids.len());
            let end = start.saturating_add(plan.chunk).min(live.ids.len());
            sample.push(end == live.ids.len());
            lanes.push(crate::contract_stage::BatchLane {
                slot: live.slot,
                state_slot: live.state_slot,
                generation: live.resume.generation,
                consumed: start as i64,
                pending: -1,
                tokens: live.ids[start..end].to_vec(),
                pages: live.pages.clone(),
                sampling: live.sampling.clone(),
                budget: live.budget,
            });
        }
        match crate::contract_stage::prefill_batch(
            &self.contracts,
            &self.s.plan,
            &plan.graph.name,
            &lanes,
            &sample,
            self.submission + 1,
        ) {
            Ok((frame, report)) => serve_out!(
                "[ batch ] cohort dry-run {}: {} write(s), {} B, prompt {}..{}; not launched",
                plan.graph.name,
                frame.writes.len(),
                report.bytes,
                report.prompt_start,
                report.prompt_end
            ),
            Err(e) => serve_err!(
                "[  warn  ] Prefill batch dry-run {}: {e:#}",
                plan.graph.name
            ),
        }
    }
}

#[cfg(test)]
mod cache_plan_bench;
#[cfg(test)]
mod tests;
