//! Background off-rank request preparation for DP-Attention + EP-MoE serving.
//!
//! Under DP4-EP4 continuous serving, each arriving turn sits in the owner rank's
//! `work` channel while the GPU executes an active decode or prefill step
//! (typically 15-65 ms), and initial bursts deliver up to `max_batch` cold turns
//! per rank. Without off-rank preparation, every JSON decode, DOM parse,
//! DSML/Jinja render, incremental BPE tokenization, and DSML schema lookup runs
//! synchronously on the GPU rank worker thread right before
//! `RankWorld::dp_ep_agree_step`, stalling all `W` lockstep GPUs on the slowest
//! rank's CPU admission work.
//!
//! This module snapshots the boot-immutable fields needed by `chat_input_with`,
//! `messages_plan_stamped`, and `responses_input_with` into a `Send + Sync`
//! [`BatchPrepEnv`], and spawns a small per-rank background worker pool attached
//! to the rank's poll front ([`DpEpPrePrepHandle`]). Whenever the poll front
//! hands off a stamped DP-EP `POST` request, it non-blockingly submits a prep
//! hint so a background worker finishes the host CPU work in parallel with
//! in-flight GPU execution and publishes the resulting [`SharedBatchPrep`] into
//! `RankWorld::batch_prep()` with `followers = 1`. When the GPU rank thread
//! subsequently enters `prepare_batch_lane`, it consumes the ready entry with
//! zero-copy `Arc::try_unwrap`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::*;
use crate::mtp_serve::SpecSampler;
use crate::rank_group::{
    BatchPrepCache, BatchPrepGuard, OwnedBatchPrepGuard, RankWorld, SharedBatchPrep,
    SharedLaneReply,
};

/// Maximum time a follower background prep worker waits for a leader preparing
/// the same cold `>= 512 B` system preamble before proceeding independently.
const COLD_PREAMBLE_WAIT_CAP: Duration = Duration::from_millis(500);

struct PreambleWaiter {
    done: Mutex<bool>,
    ready: Condvar,
}

/// Process-wide single-flight coalescer for cold shared system preambles across
/// DP-EP background prep workers, keyed by `(prompt_cache_id, preamble_key)` so
/// independent boots and tests never collide and distinct salted cold-churn
/// prompts run with zero waiting.
#[derive(Default)]
pub(super) struct ColdPreambleFlight {
    inflight: Mutex<HashMap<(u64, u64), Arc<PreambleWaiter>>>,
}

pub(super) struct ColdPreambleLeader<'a> {
    flight: &'a ColdPreambleFlight,
    key: (u64, u64),
    waiter: Arc<PreambleWaiter>,
}

impl Drop for ColdPreambleLeader<'_> {
    fn drop(&mut self) {
        {
            let mut map = self
                .flight
                .inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if map
                .get(&self.key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.waiter))
            {
                map.remove(&self.key);
            }
        }
        let mut done = self.waiter.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.waiter.ready.notify_all();
    }
}

pub(super) enum ColdPreambleRole<'a> {
    Leader(ColdPreambleLeader<'a>),
    /// The in-flight leader completed and published its cache entries.
    FollowerReady,
    /// Wait ended before the leader finished (timeout cap or `context_dead`),
    /// so retrying the raw-body cache immediately would waste a scan.
    FollowerTimedOut,
}

impl ColdPreambleFlight {
    fn global() -> &'static Self {
        static FLIGHT: OnceLock<ColdPreambleFlight> = OnceLock::new();
        FLIGHT.get_or_init(ColdPreambleFlight::default)
    }

    #[cfg(test)]
    pub(super) fn enter_with_cap(
        &self,
        key: (u64, u64),
        context_dead: &AtomicBool,
        wait_cap: Duration,
    ) -> ColdPreambleRole<'_> {
        self.enter_with_cap_inner(key, context_dead, wait_cap, || {})
    }

    /// Test-only entry point exposing `on_follower_waiting` for deterministic
    /// rendezvous without wall-clock sleeps.
    ///
    /// Contract: `on_follower_waiting` runs while the follower holds
    /// `waiter.done` and **must not block** (e.g., send on an unbounded channel
    /// or flip an atomic); blocking inside the hook would deadlock
    /// [`ColdPreambleLeader::drop`] waiting to acquire `waiter.done`.
    #[cfg(test)]
    pub(super) fn enter_with_cap_with_hook(
        &self,
        key: (u64, u64),
        context_dead: &AtomicBool,
        wait_cap: Duration,
        on_follower_waiting: impl FnOnce(),
    ) -> ColdPreambleRole<'_> {
        self.enter_with_cap_inner(key, context_dead, wait_cap, on_follower_waiting)
    }

    /// Contract: `on_follower_waiting` runs under `waiter.done` and must not
    /// block (see [`Self::enter_with_cap_with_hook`]).
    fn enter_with_cap_inner(
        &self,
        key: (u64, u64),
        context_dead: &AtomicBool,
        wait_cap: Duration,
        on_follower_waiting: impl FnOnce(),
    ) -> ColdPreambleRole<'_> {
        let existing = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(waiter) = map.get(&key) {
                Some(Arc::clone(waiter))
            } else {
                let waiter = Arc::new(PreambleWaiter {
                    done: Mutex::new(false),
                    ready: Condvar::new(),
                });
                map.insert(key, Arc::clone(&waiter));
                return ColdPreambleRole::Leader(ColdPreambleLeader {
                    flight: self,
                    key,
                    waiter,
                });
            }
        };
        if let Some(waiter) = existing {
            let deadline = Instant::now() + wait_cap;
            let mut done = waiter.done.lock().unwrap_or_else(|e| e.into_inner());
            on_follower_waiting();
            while !*done && !context_dead.load(Ordering::Acquire) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (guard, _) = waiter
                    .ready
                    .wait_timeout(done, remaining.min(Duration::from_millis(25)))
                    .unwrap_or_else(|e| e.into_inner());
                done = guard;
            }
            if *done {
                return ColdPreambleRole::FollowerReady;
            }
        }
        ColdPreambleRole::FollowerTimedOut
    }
}

enum FastChatPrep {
    Admitted(Arc<serde_json::Value>, ChatInput),
    Stop,
    Fallback,
}

#[cfg(test)]
thread_local! {
    static TEST_ADMIT_CHAT_RAW_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn record_test_admit_chat_raw_call() {
    TEST_ADMIT_CHAT_RAW_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(super) fn reset_test_admit_chat_raw_calls() {
    TEST_ADMIT_CHAT_RAW_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(super) fn test_admit_chat_raw_calls() -> usize {
    TEST_ADMIT_CHAT_RAW_CALLS.with(std::cell::Cell::get)
}

fn try_fast_chat_prep(
    env: &BatchPrepEnv,
    headers: &str,
    decoded: &[u8],
    path: &str,
) -> FastChatPrep {
    match super::raw_body_cache::admit_chat_raw_bytes_shared(
        env,
        &env.tokenizer,
        headers,
        decoded,
        path,
        env.keep_batch_payload,
    ) {
        super::raw_body_cache::RawAdmitShared::Admitted { req, input, elided } => {
            debug_assert!(
                elided.tools_declared.is_none(),
                "dp_ep_prep retains tools in SharedBatchPrep.req"
            );
            FastChatPrep::Admitted(req, input)
        }
        super::raw_body_cache::RawAdmitShared::StreamResume
        | super::raw_body_cache::RawAdmitShared::Rejected(_) => FastChatPrep::Stop,
        super::raw_body_cache::RawAdmitShared::Fallback => FastChatPrep::Fallback,
    }
}

/// Minimum bounded channel capacity for background DP-EP pre-prep hints.
/// Covers full C1024/C2048 bursts per rank (`256..=512` slots + queued turns)
/// without dropping hints while keeping memory strictly bounded.
const MIN_PRE_PREP_QUEUE: usize = 1024;

/// Read-only boot context required to parse, validate, render, and tokenize a
/// chat/messages/responses request via [`chat_input_with`] and
/// [`responses_input_with`]. Implemented by both [`Serving`] (the rank worker
/// thread) and [`BatchPrepEnv`] (the off-rank background worker pool) so both
/// paths share one single implementation with zero divergence.
pub(crate) trait ChatInputContext {
    fn contract(&self) -> bool;
    fn logprob_geometry(&self) -> Option<&LogprobGeometry>;
    fn logprob_surface_error(&self) -> Option<&crate::logprobs_claim::SurfaceError>;
    fn prompt_logprob_surface(&self) -> &PromptLogprobSurface;
    fn chat(&self) -> &crate::chat_frontend::ChatFrontend;
    fn native_schemas(&self) -> &crate::grammar_serve::NativeSchemaCache;
    fn render(&self) -> &ember_core::chat::RenderOptions;
    fn grammar(&self) -> Option<&crate::grammar_serve::GrammarBoot>;
    fn packed_grammar_engine(&self) -> Option<&ember_core::grammar::GrammarEngine>;
    fn speculation_mode(&self) -> super::speculative_only::Speculation;
    fn allow_ignore_eos(&self) -> bool;
    fn allow_test_requests(&self) -> bool;
    fn self_test(&self) -> Option<&crate::serve::self_test::SelfTest>;
    fn contracts(&self) -> &crate::contract_stage::PackageContracts;
    fn model_defaults(&self) -> &ModelDefaults;
    fn defaults(&self) -> &Defaults;
    fn greedy(&self) -> bool;
    fn image_bounds(&self) -> (u64, u64);
    fn image_geometry(&self) -> Option<crate::contract_stage::ImageFrontend>;
    fn audio_silence_rms(&self) -> f32;
    fn packed_masks_enabled(&self) -> bool;
    fn mtp_request_eligible(
        &self,
        images: usize,
        logprobs: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
    ) -> bool;
    fn speculative_only(&self) -> bool;
    fn mtp_sampling_supported(&self, sampling: &ember_core::stage::Sampling) -> bool;
    fn reply_continue_allowed(&self) -> bool;
    fn continue_allowed(&self) -> bool;
    fn prompt_tokens(&self) -> &Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>>;
    fn raw_body_cache(&self) -> &super::raw_body_cache::RawChatPrefixCache;
    fn load_plan(&self) -> Option<&ember_core::LoadPlan>;
    fn context_limit_tokens(&self) -> u64;
    fn request_window_tokens(&self) -> u64;
    fn page_tokens(&self) -> usize;
}

impl ChatInputContext for Serving {
    fn contract(&self) -> bool {
        self.contract
    }

    fn logprob_geometry(&self) -> Option<&LogprobGeometry> {
        self.logprob_geometry.as_ref()
    }

    fn logprob_surface_error(&self) -> Option<&crate::logprobs_claim::SurfaceError> {
        self.logprob_surface_error.as_ref()
    }

    fn prompt_logprob_surface(&self) -> &PromptLogprobSurface {
        &self.prompt_logprob_surface
    }

    fn chat(&self) -> &crate::chat_frontend::ChatFrontend {
        &self.chat
    }

    fn native_schemas(&self) -> &crate::grammar_serve::NativeSchemaCache {
        &self.native_schemas
    }

    fn render(&self) -> &ember_core::chat::RenderOptions {
        &self.render
    }

    fn grammar(&self) -> Option<&crate::grammar_serve::GrammarBoot> {
        self.grammar.as_ref()
    }

    fn packed_grammar_engine(&self) -> Option<&ember_core::grammar::GrammarEngine> {
        self.packed_masks
            .as_ref()
            .and_then(mtp::packed_mask::PackedMasks::grammar_engine)
    }

    fn speculation_mode(&self) -> super::speculative_only::Speculation {
        self.speculation(self.mtp)
    }

    fn allow_ignore_eos(&self) -> bool {
        self.allow_ignore_eos
    }

    fn allow_test_requests(&self) -> bool {
        self.allow_test_requests
    }

    fn self_test(&self) -> Option<&crate::serve::self_test::SelfTest> {
        self.self_test.as_deref()
    }

    fn contracts(&self) -> &crate::contract_stage::PackageContracts {
        &self.contracts
    }

    fn model_defaults(&self) -> &ModelDefaults {
        &self.model_defaults
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn greedy(&self) -> bool {
        self.greedy
    }

    fn image_bounds(&self) -> (u64, u64) {
        self.image_bounds
    }

    fn image_geometry(&self) -> Option<crate::contract_stage::ImageFrontend> {
        self.image_geometry
    }

    fn audio_silence_rms(&self) -> f32 {
        self.audio_silence_rms
    }

    fn packed_masks_enabled(&self) -> bool {
        self.packed_masks.is_some()
    }

    fn mtp_request_eligible(
        &self,
        images: usize,
        logprobs: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
    ) -> bool {
        Serving::mtp_request_eligible(self, images, logprobs, test, sampling)
    }

    fn speculative_only(&self) -> bool {
        Serving::speculative_only(self)
    }

    fn mtp_sampling_supported(&self, sampling: &ember_core::stage::Sampling) -> bool {
        Serving::mtp_sampling_supported(self, sampling)
    }

    fn reply_continue_allowed(&self) -> bool {
        Serving::reply_continue_allowed(self)
    }

    fn continue_allowed(&self) -> bool {
        Serving::continue_allowed(self)
    }

    fn prompt_tokens(&self) -> &Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>> {
        &self.prompt_tokens
    }

    fn raw_body_cache(&self) -> &super::raw_body_cache::RawChatPrefixCache {
        &self.raw_body_cache
    }

    fn load_plan(&self) -> Option<&ember_core::LoadPlan> {
        Some(Serving::load_plan(self))
    }

    fn context_limit_tokens(&self) -> u64 {
        Serving::context_limit_tokens(self)
    }

    fn request_window_tokens(&self) -> u64 {
        Serving::request_window_tokens(self)
    }

    fn page_tokens(&self) -> usize {
        self.page_tokens
    }
}

/// Thread-safe snapshot of one rank's boot-immutable request-preparation state.
///
/// Built once after `Serving` completes boot setup and shared across the rank's
/// background DP-EP pre-preparation workers.
pub(crate) struct BatchPrepEnv {
    rank: usize,
    world: bool,
    context_dead: Arc<AtomicBool>,
    files: Arc<files::FileStore>,
    continuations: Arc<continuations::ContinuationStore>,
    cache_epoch: Instant,
    api_keys: Option<Arc<api_keys::ApiKeys>>,
    tokenizer: Arc<ember_core::Tokenizer>,
    prompt_tokens: Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    pub(super) prompt_cache_id: u64,
    raw_body_cache: Arc<super::raw_body_cache::RawChatPrefixCache>,
    native_schemas: Arc<crate::grammar_serve::NativeSchemaCache>,
    chat: crate::chat_frontend::ChatFrontend,
    render: ember_core::chat::RenderOptions,
    contracts: crate::contract_stage::PackageContracts,
    contract: bool,
    logprob_geometry: Option<LogprobGeometry>,
    logprob_surface_error: Option<crate::logprobs_claim::SurfaceError>,
    prompt_logprob_surface: PromptLogprobSurface,
    grammar: Option<crate::grammar_serve::GrammarBoot>,
    packed_grammar_engine: Option<ember_core::grammar::GrammarEngine>,
    speculation_mode: super::speculative_only::Speculation,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    self_test: Option<Arc<crate::serve::self_test::SelfTest>>,
    model_defaults: ModelDefaults,
    defaults: Defaults,
    greedy: bool,
    image_bounds: (u64, u64),
    image_geometry: Option<crate::contract_stage::ImageFrontend>,
    audio_silence_rms: f32,
    packed_masks_enabled: bool,
    mtp_catalog_present: bool,
    mtp_sampler: SpecSampler,
    dense_decode: bool,
    reply_continue_allowed: bool,
    continue_allowed: bool,
    context_limit_tokens: u64,
    request_window_tokens: u64,
    page_tokens: usize,
    keep_batch_payload: bool,
    session_cache: bool,
    prefix_boot: Option<PrefixBoot>,
}

// Guarantee at compile time that the background prep snapshot stays `Send + Sync`.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BatchPrepEnv>();
};

impl Serving {
    /// Snapshot the boot-immutable fields and shared thread-safe caches needed
    /// for off-rank DP-EP background request preparation.
    pub(crate) fn batch_prep_env(&self, context_dead: Arc<AtomicBool>) -> BatchPrepEnv {
        let prompt_cache_id = self
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .id();
        BatchPrepEnv {
            rank: self.rank,
            world: self.world,
            context_dead,
            files: Arc::clone(&self.files),
            continuations: Arc::clone(&self.continuations),
            cache_epoch: self.cache_epoch,
            api_keys: self.api_keys.clone(),
            tokenizer: Arc::clone(&self.tokenizer),
            prompt_tokens: Arc::clone(&self.prompt_tokens),
            prompt_cache_id,
            raw_body_cache: Arc::clone(&self.raw_body_cache),
            native_schemas: Arc::clone(&self.native_schemas),
            chat: self.chat.clone(),
            render: self.render.clone(),
            contracts: self.contracts.clone(),
            contract: self.contract,
            logprob_geometry: self.logprob_geometry.clone(),
            logprob_surface_error: self.logprob_surface_error.clone(),
            prompt_logprob_surface: self.prompt_logprob_surface.clone(),
            grammar: self.grammar.clone(),
            packed_grammar_engine: self
                .packed_masks
                .as_ref()
                .and_then(mtp::packed_mask::PackedMasks::grammar_engine)
                .cloned(),
            speculation_mode: self.speculation(self.mtp),
            allow_ignore_eos: self.allow_ignore_eos,
            allow_test_requests: self.allow_test_requests,
            self_test: self.self_test.clone(),
            model_defaults: self.model_defaults,
            defaults: self.defaults,
            greedy: self.greedy,
            image_bounds: self.image_bounds,
            image_geometry: self.image_geometry,
            audio_silence_rms: self.audio_silence_rms,
            packed_masks_enabled: self.packed_masks.is_some(),
            mtp_catalog_present: self.mtp_catalog.is_some(),
            mtp_sampler: self
                .mtp_catalog
                .as_ref()
                .map_or(SpecSampler::GatheredLogits, |c| c.sampler()),
            dense_decode: self.dense_decode,
            reply_continue_allowed: self.reply_continue_allowed(),
            continue_allowed: self.continue_allowed(),
            context_limit_tokens: self.context_limit_tokens(),
            request_window_tokens: self.request_window_tokens(),
            page_tokens: self.page_tokens,
            keep_batch_payload: self.keep_batch_payload(),
            session_cache: self.session_cache,
            prefix_boot: self.prefix_boot.clone(),
        }
    }
}

impl ChatInputContext for BatchPrepEnv {
    fn contract(&self) -> bool {
        self.contract
    }

    fn logprob_geometry(&self) -> Option<&LogprobGeometry> {
        self.logprob_geometry.as_ref()
    }

    fn logprob_surface_error(&self) -> Option<&crate::logprobs_claim::SurfaceError> {
        self.logprob_surface_error.as_ref()
    }

    fn prompt_logprob_surface(&self) -> &PromptLogprobSurface {
        &self.prompt_logprob_surface
    }

    fn chat(&self) -> &crate::chat_frontend::ChatFrontend {
        &self.chat
    }

    fn native_schemas(&self) -> &crate::grammar_serve::NativeSchemaCache {
        &self.native_schemas
    }

    fn render(&self) -> &ember_core::chat::RenderOptions {
        &self.render
    }

    fn grammar(&self) -> Option<&crate::grammar_serve::GrammarBoot> {
        self.grammar.as_ref()
    }

    fn packed_grammar_engine(&self) -> Option<&ember_core::grammar::GrammarEngine> {
        self.packed_grammar_engine.as_ref()
    }

    fn speculation_mode(&self) -> super::speculative_only::Speculation {
        self.speculation_mode
    }

    fn allow_ignore_eos(&self) -> bool {
        self.allow_ignore_eos
    }

    fn allow_test_requests(&self) -> bool {
        self.allow_test_requests
    }

    fn self_test(&self) -> Option<&crate::serve::self_test::SelfTest> {
        self.self_test.as_deref()
    }

    fn contracts(&self) -> &crate::contract_stage::PackageContracts {
        &self.contracts
    }

    fn model_defaults(&self) -> &ModelDefaults {
        &self.model_defaults
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn greedy(&self) -> bool {
        self.greedy
    }

    fn image_bounds(&self) -> (u64, u64) {
        self.image_bounds
    }

    fn image_geometry(&self) -> Option<crate::contract_stage::ImageFrontend> {
        self.image_geometry
    }

    fn audio_silence_rms(&self) -> f32 {
        self.audio_silence_rms
    }

    fn packed_masks_enabled(&self) -> bool {
        self.packed_masks_enabled
    }

    fn mtp_request_eligible(
        &self,
        images: usize,
        logprobs: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
    ) -> bool {
        self.mtp_catalog_present
            && (images == 0 || !self.dense_decode)
            && !logprobs
            && self.contracts.model.audio.is_none()
            && !test.forces_dense()
            && self.mtp_sampling_supported(sampling)
    }

    fn speculative_only(&self) -> bool {
        !self.dense_decode && self.mtp_catalog_present
    }

    fn mtp_sampling_supported(&self, sampling: &ember_core::stage::Sampling) -> bool {
        !self.mtp_catalog_present
            || self
                .mtp_sampler
                .supports_sampling(sampling, self.contracts.model.vocabulary)
    }

    fn reply_continue_allowed(&self) -> bool {
        self.reply_continue_allowed
    }

    fn continue_allowed(&self) -> bool {
        self.continue_allowed
    }

    fn prompt_tokens(&self) -> &Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>> {
        &self.prompt_tokens
    }

    fn raw_body_cache(&self) -> &super::raw_body_cache::RawChatPrefixCache {
        &self.raw_body_cache
    }

    fn load_plan(&self) -> Option<&ember_core::LoadPlan> {
        None
    }

    fn context_limit_tokens(&self) -> u64 {
        self.context_limit_tokens
    }

    fn request_window_tokens(&self) -> u64 {
        self.request_window_tokens
    }

    fn page_tokens(&self) -> usize {
        self.page_tokens
    }
}

/// Prepare one stamped DP-EP request off the GPU rank worker thread and publish
/// the single-owner result into `world.batch_prep()`.
///
/// Any refusal, authorization failure, uploaded-file Messages request, media
/// payload, stream-resume request, or parse error drops the claim guard
/// unpublished (`Entry::Uncached`) so the rank thread's `prepare_batch_lane`
/// falls back to `prepare_batch_lane_local` and answers with bit-identical HTTP
/// status, body, headers, and metrics.
enum ClaimGuard<'a> {
    Borrowed(BatchPrepGuard<'a>),
    Owned(OwnedBatchPrepGuard),
}

impl ClaimGuard<'_> {
    fn publish(self, prep: Arc<SharedBatchPrep>, followers: usize) {
        match self {
            Self::Borrowed(guard) => guard.publish(prep, followers),
            Self::Owned(guard) => guard.publish(prep, followers),
        }
    }
}

#[cfg(test)]
pub(crate) fn pre_prepare_dp_ep_batch_lane(
    env: &BatchPrepEnv,
    world: &RankWorld,
    method: &str,
    path: &str,
    body: &[u8],
    headers: &str,
) {
    pre_prepare_dp_ep_batch_lane_inner(
        env,
        world,
        method,
        path,
        body,
        headers,
        None,
        ColdPreambleFlight::global(),
        COLD_PREAMBLE_WAIT_CAP,
        || {},
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pre_prepare_dp_ep_batch_lane_with_flight(
    env: &BatchPrepEnv,
    world: &RankWorld,
    method: &str,
    path: &str,
    body: &[u8],
    headers: &str,
    flight: &ColdPreambleFlight,
    wait_cap: Duration,
    on_follower_waiting: impl FnOnce(),
) {
    pre_prepare_dp_ep_batch_lane_inner(
        env,
        world,
        method,
        path,
        body,
        headers,
        None,
        flight,
        wait_cap,
        on_follower_waiting,
    );
}

#[allow(clippy::too_many_arguments)]
fn pre_prepare_dp_ep_batch_lane_inner(
    env: &BatchPrepEnv,
    world: &RankWorld,
    method: &str,
    path: &str,
    body: &[u8],
    headers: &str,
    preclaimed: Option<OwnedBatchPrepGuard>,
    flight: &ColdPreambleFlight,
    wait_cap: Duration,
    on_follower_waiting: impl FnOnce(),
) {
    if env.context_dead.load(Ordering::Acquire) {
        return;
    }
    if crate::serve::self_test::window_active(env.self_test.as_deref()) {
        return;
    }
    let Some(shape) = BatchShape::from_path(path) else {
        return;
    };
    if !batchable_chat_request(env.contract, method, path)
        || batch_lane_refusal(shape, path, headers)
    {
        return;
    }
    if shape == BatchShape::Messages && !env.files.is_empty() {
        return;
    }
    if !pre_prepare_authorized(env.api_keys.as_deref(), shape.protocol(), headers) {
        return;
    }
    let stamp = RequestStamp::from_headers(headers);
    let Some(stamp_key) = stamp.witness_key() else {
        return;
    };
    let guard = match preclaimed {
        Some(owned) => ClaimGuard::Owned(owned),
        None => {
            let Some(borrowed) = world
                .batch_prep()
                .try_claim_dp_ep_shard((stamp_key, path.to_string()))
            else {
                return;
            };
            ClaimGuard::Borrowed(borrowed)
        }
    };
    let Ok(decoded) = crate::http_body::decode_cow(body, headers, MAX_REQUEST_BODY_BYTES) else {
        return;
    };
    let mut delta_tokens_saved = 0u64;
    let prepared: Option<(Arc<serde_json::Value>, ChatInput, SharedLaneReply)> = match shape {
        BatchShape::Chat => match try_fast_chat_prep(env, headers, &decoded, path) {
            FastChatPrep::Admitted(req, input) => Some((req, input, SharedLaneReply::Chat)),
            FastChatPrep::Stop => return,
            FastChatPrep::Fallback => {
                // During a cold arrival storm, coalesce concurrent workers
                // sharing an uncached leading system preamble (>= 512 B) behind
                // one leader so siblings retry into the populated raw-body and
                // shared-system token caches instead of stampeding full JSON +
                // DSML + BPE in parallel.
                let mut fast_retry = None;
                let _leader_guard = if !env.keep_batch_payload && env.chat().is_native() {
                    if let Some(preamble_key) =
                        super::raw_body_cache::cold_chat_preamble_key(&decoded)
                    {
                        match flight.enter_with_cap_inner(
                            (env.prompt_cache_id, preamble_key),
                            &env.context_dead,
                            wait_cap,
                            on_follower_waiting,
                        ) {
                            ColdPreambleRole::Leader(leader) => Some(leader),
                            ColdPreambleRole::FollowerReady => {
                                match try_fast_chat_prep(env, headers, &decoded, path) {
                                    FastChatPrep::Admitted(req, input) => {
                                        fast_retry = Some((req, input, SharedLaneReply::Chat));
                                        None
                                    }
                                    FastChatPrep::Stop => return,
                                    FastChatPrep::Fallback => None,
                                }
                            }
                            ColdPreambleRole::FollowerTimedOut => {
                                if env.context_dead.load(Ordering::Acquire) {
                                    return;
                                }
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(hit) = fast_retry {
                    Some(hit)
                } else {
                    pre_prepare_chat_fallback(
                        env,
                        &env.tokenizer,
                        path,
                        headers,
                        &decoded,
                        env.keep_batch_payload,
                        &mut delta_tokens_saved,
                        |req| {
                            let local_now_ms = u64::try_from(env.cache_epoch.elapsed().as_millis())
                                .unwrap_or(u64::MAX);
                            let now_ms =
                                crate::rank_group::continuation_clock::effective_continuation_now_ms(
                                    env.world,
                                    headers,
                                    local_now_ms,
                                );
                            env.continuations.expand_chat_request_measured(
                                req,
                                &files::scope(headers),
                                headers,
                                now_ms,
                            )
                        },
                    )
                }
            }
        },
        BatchShape::Messages => {
            let deepseek_surface = path.starts_with("/anthropic/");
            match super::raw_body_cache::admit_messages_raw_bytes(
                env,
                &env.tokenizer,
                headers,
                &decoded,
                &stamp,
                deepseek_surface,
                true,
                env.keep_batch_payload,
            ) {
                super::raw_body_cache::RawMessagesAdmit::Admitted {
                    req, input, plan, ..
                } => {
                    let shared_req =
                        compact_shared_req(req, env.keep_batch_payload || input.has_grammar());
                    Some((shared_req, input, SharedLaneReply::Messages(plan)))
                }
                super::raw_body_cache::RawMessagesAdmit::Rejected(_) => return,
                super::raw_body_cache::RawMessagesAdmit::Fallback => {
                    let Ok(req) = parse_batch_json(&decoded) else {
                        return;
                    };
                    if requests_stream_resume(headers, &req) {
                        return;
                    }
                    messages_plan_stamped(&req, &stamp, deepseek_surface)
                        .ok()
                        .and_then(|(canonical, plan)| {
                            drop(req);
                            match chat_input_with_raw(
                                env,
                                &env.tokenizer,
                                &canonical,
                                "/v1/messages",
                                None,
                                !env.keep_batch_payload,
                            ) {
                                Ok(super::raw_body_cache::ChatInputRawOutcome::Admitted(
                                    input,
                                    hint,
                                )) => {
                                    if ember_core::grammar_schema::validate_raw_request_schema_bounds(
                                        &canonical, &decoded,
                                    )
                                    .is_err()
                                    {
                                        return None;
                                    }
                                    if let Some(hint) = hint.as_ref() {
                                        super::raw_body_cache::record_messages_raw_body_from_full(
                                            env.raw_body_cache(),
                                            &decoded,
                                            &canonical,
                                            hint,
                                            &input,
                                            deepseek_surface,
                                            true,
                                            env.keep_batch_payload,
                                        );
                                    }
                                    let shared_req = compact_shared_req(
                                        canonical,
                                        env.keep_batch_payload || input.has_grammar(),
                                    );
                                    Some((shared_req, input, SharedLaneReply::Messages(plan)))
                                }
                                _ => None,
                            }
                        })
                }
            }
        }
        BatchShape::Responses => match super::raw_body_cache::admit_responses_raw_bytes(
            env,
            &env.tokenizer,
            headers,
            &decoded,
            &stamp,
            env.keep_batch_payload,
            true,
        ) {
            super::raw_body_cache::RawResponsesAdmit::Admitted {
                req, input, plan, ..
            } => {
                let shared_req =
                    compact_shared_req(req, env.keep_batch_payload || input.has_grammar());
                Some((shared_req, input, SharedLaneReply::Responses(plan)))
            }
            super::raw_body_cache::RawResponsesAdmit::Rejected(_) => return,
            super::raw_body_cache::RawResponsesAdmit::Fallback => {
                let Ok(req) = parse_batch_json(&decoded) else {
                    return;
                };
                if requests_stream_resume(headers, &req) {
                    return;
                }
                responses_input_with_raw(env, &env.tokenizer, &req, &stamp, !env.keep_batch_payload)
                    .ok()
                    .and_then(|parsed| {
                        ember_core::grammar_schema::validate_raw_request_schema_bounds(
                            &parsed.chat,
                            &decoded,
                        )
                        .ok()?;
                        if let Some(hint) = parsed.hint.as_ref() {
                            super::raw_body_cache::record_responses_raw_body_from_full(
                                env.raw_body_cache(),
                                &decoded,
                                &req,
                                &parsed.chat,
                                hint,
                                parsed.cached_tools,
                                &parsed.input,
                                parsed.fast_ok,
                                env.keep_batch_payload,
                            );
                        }
                        let shared_req = compact_shared_req(
                            parsed.chat,
                            env.keep_batch_payload || parsed.input.has_grammar(),
                        );
                        Some((
                            shared_req,
                            parsed.input,
                            SharedLaneReply::Responses(parsed.plan),
                        ))
                    })
            }
        },
    };
    let Some((mut shared_req, mut input, reply)) = prepared else {
        return;
    };
    apply_header_cache_salt(&mut input, headers);
    apply_header_timings(&mut input, headers);
    apply_header_priority_to_shared_req(&mut shared_req, headers);
    if apply_header_prefix_requirement(&mut input, headers).is_err() {
        return;
    }
    // Pre-compute the resident session-cache `BlockChain` (and dual-mode
    // `dm_chain` when sibling ranks hold parked Wide snapshots) here on the
    // background CPU worker so long-context (100k-450k token) SHA-256 hashing
    // and `PromptTokenCache` mutex probing never stall the GPU wave barrier.
    let page_tokens = env.page_tokens.max(1);
    let local_chain =
        if env.session_cache && !input.test.bypasses_cache() && input.ids.len() >= page_tokens {
            env.prefix_boot.as_ref().map(|boot| {
                let render = prefix_render(input.reasoning_expected, &env.render);
                let meta_key = boot.key_with_salt(Vec::new(), render, input.cache_salt);
                crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                    &env.prompt_tokens,
                    input.ids.as_slice(),
                    page_tokens,
                    meta_key.domain_digest(),
                )
            })
        } else {
            None
        };
    let dm_chain = if local_chain.is_some()
        && input.images.is_empty()
        && input.audio.is_none()
        && input.media.is_empty()
        && world.dual_mode().is_some_and(|dm| {
            dm.active_mode() == crate::dual_mode::ExecutionMode::Wide
                && dm.has_wide_peer_parked_checkpoints(env.rank)
        }) {
        let dm_domain = crate::prefix_cache::CacheSalt::dual_mode_domain(input.cache_salt);
        Some(
            crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                &env.prompt_tokens,
                input.ids.as_slice(),
                page_tokens,
                dm_domain,
            ),
        )
    } else {
        None
    };
    guard.publish(
        Arc::new(SharedBatchPrep {
            req: shared_req,
            input,
            reply,
            local_chain,
            dm_chain,
            delta_tokens_saved,
        }),
        1,
    );
}

pub(crate) struct PrePrepTask {
    pub(super) _continuation: Option<Arc<super::continuations::dispatch::Read>>,
    method: String,
    path: String,
    body: Vec<u8>,
    headers: String,
    stamp_key: String,
    guard: Option<OwnedBatchPrepGuard>,
}

impl PrePrepTask {
    /// Release any front-claimed `Entry::InFlight` guard cleanly without
    /// leaving an `Entry::Uncached` tombstone when the poll front fails to
    /// enqueue the corresponding `Job`.
    pub(crate) fn cancel(mut self) {
        if let Some(guard) = self.guard.take() {
            guard.cancel();
        }
    }
}

/// Non-blocking handle held by one DP-EP rank's poll front (`FrontConfig`) to
/// submit stamped incoming requests to the rank's background prep worker pool.
///
/// Cloning shares the same bounded channel; when all handles drop on front
/// shutdown, the background workers exit cleanly.
#[derive(Clone)]
pub(crate) struct DpEpPrePrepHandle {
    tx: mpsc::SyncSender<PrePrepTask>,
    world: Arc<RankWorld>,
}

impl DpEpPrePrepHandle {
    /// Spawn the default per-rank background prep worker pool (`4` workers on
    /// hosts with at least 16 hardware threads for C512 bursts, `2` above 4
    /// threads, `1` otherwise).
    pub(crate) fn spawn(env: BatchPrepEnv, world: Arc<RankWorld>, queue_cap: usize) -> Self {
        let workers = std::thread::available_parallelism()
            .map(|n| match n.get() {
                16.. => 4,
                5..=15 => 2,
                _ => 1,
            })
            .unwrap_or(1);
        Self::spawn_with_workers(env, world, queue_cap, workers)
    }

    pub(crate) fn spawn_with_workers(
        env: BatchPrepEnv,
        world: Arc<RankWorld>,
        queue_cap: usize,
        workers: usize,
    ) -> Self {
        let workers = workers.max(1);
        let cap = queue_cap.max(MIN_PRE_PREP_QUEUE);
        let (tx, rx) = mpsc::sync_channel::<PrePrepTask>(cap);
        let rx = Arc::new(Mutex::new(rx));
        let rank = env.rank;
        let env = Arc::new(env);
        for idx in 0..workers {
            let rx = Arc::clone(&rx);
            let env = Arc::clone(&env);
            let world = Arc::clone(&world);
            let name = format!("dp-ep-prep-r{rank}-{idx}");
            let spawn = std::thread::Builder::new().name(name).spawn(move || loop {
                let task = {
                    let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                let Ok(task) = task else {
                    break;
                };
                pre_prepare_dp_ep_batch_lane_inner(
                    &env,
                    &world,
                    &task.method,
                    &task.path,
                    &task.body,
                    &task.headers,
                    task.guard,
                    ColdPreambleFlight::global(),
                    COLD_PREAMBLE_WAIT_CAP,
                    || {},
                );
            });
            if let Err(err) = spawn {
                serve_err!(
                    "[  warn  ] DP-EP rank {rank} pre-prep worker {idx} spawn failed: {err}; \
                     falling back to inline admission prep"
                );
                break;
            }
        }
        Self { tx, world }
    }

    /// Cheap poll-front filter that builds a [`PrePrepTask`] only for stamped
    /// `POST` requests targeting batchable Chat/Messages/Responses routes.
    /// Returns `None` without copying `body` for `/internal/dp-ep-barrier`,
    /// `/health`, `/metrics`, unstamped requests, or non-batchable routes.
    pub(crate) fn make_task(
        &self,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &str,
    ) -> Option<PrePrepTask> {
        if method != "POST" {
            return None;
        }
        BatchShape::from_path(path)?;
        let stamp_key = RequestStamp::from_headers(headers).witness_key()?;
        Some(PrePrepTask {
            _continuation: None,
            method: method.to_owned(),
            path: path.to_owned(),
            body: body.to_vec(),
            headers: headers.to_owned(),
            stamp_key,
            guard: None,
        })
    }

    /// Claim `Entry::InFlight` for `task` in `world.batch_prep()` BEFORE the
    /// poll front hands the `Job` to the GPU rank thread. Prevents the rank
    /// from racing ahead of worker wakeup, writing an `Entry::Uncached`
    /// tombstone, and running synchronous inline JSON + BPE on the wave barrier.
    pub(crate) fn claim_inflight(&self, task: &mut PrePrepTask) {
        if task.guard.is_none() {
            task.guard = BatchPrepCache::try_claim_dp_ep_shard_owned(
                &self.world,
                (task.stamp_key.clone(), task.path.clone()),
            );
        }
    }

    /// Non-blockingly enqueue a prepared task onto the worker pool. If the
    /// bounded channel is momentarily saturated, dropping the rejected task
    /// transitions any claimed `InFlight` guard to `Entry::Uncached` and wakes
    /// waiters so the rank thread prepares locally with identical results.
    pub(crate) fn submit(&self, mut task: PrePrepTask) {
        self.claim_inflight(&mut task);
        if let Err(err) = self.tx.try_send(task) {
            drop(err);
        }
    }
}
