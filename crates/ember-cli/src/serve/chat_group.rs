//! Zero-recompute multi-choice (`n > 1`) fan-out on `/v1/chat/completions`
//! (`inference#1032` parity, Refs #2334).
//!
//! Strictly Class A: `n == 1` (the default) stays on the untouched single-choice
//! batch/single paths with zero overhead or wire differences.
//!
//! When a `/v1/chat/completions` request asks for `n > 1`:
//! 1. Jinja rendering and tokenization run **once** (`Arc<Vec<u32>>` shared
//!    across all `n` choices; per-choice `sampling.seed = base_seed + index`).
//! 2. **Pioneer-first zero-recompute prefill**: Wave 1 admits and prefills
//!    choice `0` first, then publishes choice `0`'s completed prompt KV/state
//!    checkpoint immediately via [`Serving::publish_early_prefill_prefix`]
//!    (before choice `0` finishes decoding). Choices `1..n` then admit against
//!    that live checkpoint as prefix-cache hits (**zero prompt recompute**) and
//!    decode together with choice `0` in lockstep batched decode waves.
//! 3. Buffered replies assemble `choices[0..n]` in ascending index order with
//!    prompt tokens billed once and completion tokens summed across choices;
//!    streaming SSE interleaves per-choice deltas carrying `"index": i`,
//!    finishing with one optional aggregated usage chunk and one `[DONE]`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use super::*;

/// Maximum independent choices one `/v1/chat/completions` request may ask for,
/// matching [`MAX_COMPLETION_CHOICES`].
pub(crate) const MAX_CHAT_CHOICES: usize = MAX_COMPLETION_CHOICES;

/// Validated `n` value from a chat request body (`1` when absent or `null`).
pub(crate) fn request_chat_n(req: &serde_json::Value) -> usize {
    req.get("n")
        .and_then(serde_json::Value::as_i64)
        .map_or(1, |n| n.max(1) as usize)
}

/// Pre-header boot capability gate for multi-choice chat fan-out, mirroring
/// [`completion_group_boot_refusal`].
pub(crate) fn chat_group_boot_refusal(
    multi_rank: bool,
    speculation: Speculation,
    contract: bool,
) -> Option<CompletionGroupRefusal> {
    if multi_rank {
        return Some(CompletionGroupRefusal::Protocol(
            ProtocolError::bad_request(
                "n > 1 on /v1/chat/completions is not served by a multi-rank world: the \
                 chat-group driver has no step plan to agree a refused state; send n = 1",
            ),
        ));
    }
    match speculation {
        Speculation::Off => {}
        Speculation::On => {
            return Some(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request(
                    "n > 1 on /v1/chat/completions is not supported with the speculative \
                     serving path; send n = 1",
                ),
            ));
        }
        Speculation::Only => {
            return Some(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request(
                    "n > 1 on /v1/chat/completions is not supported with the speculative boot, \
                     and this package has no dense decode graphs to serve it; send n = 1",
                ),
            ));
        }
    }
    if !contract {
        return Some(CompletionGroupRefusal::Protocol(
            ProtocolError::bad_request(
                "n > 1 on /v1/chat/completions requires contract serving; restart ember serve \
                 with --contract or send n = 1",
            ),
        ));
    }
    None
}

/// Request-level controls not supported on the multi-choice chat fan-out path,
/// refused cleanly with a typed 400 before any SSE header or device work.
pub(crate) fn chat_group_request_refusal(input: &ChatInput) -> Option<ProtocolError> {
    if input.test.needs_single_path() {
        return Some(ProtocolError::bad_request(
            "ember_test.session_cache and ember_test.mtp are served on the single-request path; \
             send n = 1",
        ));
    }
    if !input.images.is_empty() || input.audio.is_some() {
        return Some(ProtocolError::bad_request(
            "multimodal inputs with n > 1 on /v1/chat/completions are not supported; send n = 1",
        ));
    }
    if input.has_grammar() {
        return Some(ProtocolError::bad_request(
            "grammar-constrained structured output and legacy tool calls with n > 1 on \
             /v1/chat/completions are not supported; send n = 1",
        ));
    }
    if input.logprobs.is_some() {
        return Some(ProtocolError::bad_request(
            "logprobs with n > 1 on /v1/chat/completions are not supported; send n = 1",
        ));
    }
    None
}

/// Shared request-level answer accumulator across all `n` choices of one
/// `/v1/chat/completions` multi-choice request.
pub(crate) struct ChatGroupState {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) streaming: bool,
    pub(crate) include_usage: bool,
    pub(crate) include_timings: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) started: std::time::Instant,
    pub(crate) first_token: Option<std::time::Instant>,
    pub(crate) last_token: Option<std::time::Instant>,
    pub(crate) prefill_us: u64,
    pub(crate) prefill_measured: bool,
    pub(crate) itl_ms: Vec<f64>,
    pub(crate) n: usize,
    pub(crate) finished: usize,
    pub(crate) cancelled: bool,
    /// Per-choice finished `choices[i]` object (`index == i`), `None` until complete.
    pub(crate) choices: Vec<Option<serde_json::Value>>,
    /// Prompt tokens billed once for the shared prompt.
    pub(crate) prompt_tokens: u64,
    /// Cached tokens reported by choice 0 (the pioneer's admission lookup).
    pub(crate) cached_tokens: u64,
    /// Generated completion tokens per choice.
    pub(crate) generated: Vec<u64>,
    /// Number of choices that ran a cold prompt prefill (ideally 1 on cold prompts, 0 on warm).
    pub(crate) pioneer_prefills: usize,
    /// Number of non-pioneer sibling choices that restored from prefix cache (zero recompute).
    pub(crate) sibling_cache_hits: usize,
    /// True when the request asked for `return_token_ids: true` so the buffered
    /// reply streams `prompt_token_ids` directly via `serialize_chat_reply_body_with_logprobs`.
    pub(crate) deferred_prompt_token_ids: bool,
    /// First non-normal finish detail (e.g. `kv_pool_pages_exhausted`) reported by any choice.
    pub(crate) finish_detail: Option<&'static str>,
}

impl ChatGroupState {
    pub(crate) fn new(
        id: String,
        created: u64,
        model: String,
        n: usize,
        prompt_tokens: u64,
        streaming: bool,
        include_usage: bool,
        continuous_usage_stats: bool,
    ) -> Self {
        Self {
            id,
            created,
            model,
            streaming,
            include_usage,
            include_timings: false,
            continuous_usage_stats,
            started: std::time::Instant::now(),
            first_token: None,
            last_token: None,
            prefill_us: 0,
            prefill_measured: false,
            itl_ms: Vec::new(),
            n,
            finished: 0,
            cancelled: false,
            choices: vec![None; n],
            prompt_tokens,
            cached_tokens: 0,
            generated: vec![0; n],
            pioneer_prefills: 0,
            sibling_cache_hits: 0,
            deferred_prompt_token_ids: false,
            finish_detail: None,
        }
    }

    pub(crate) fn set_generated(&mut self, index: usize, generated: usize) {
        if let Some(slot) = self.generated.get_mut(index) {
            *slot = generated as u64;
        }
    }

    pub(crate) fn total_generated(&self) -> u64 {
        self.generated.iter().sum()
    }

    pub(crate) fn chat_usage(&self) -> super::wire::ChatUsage {
        super::wire::ChatUsage::new(self.prompt_tokens, self.total_generated())
    }

    pub(crate) fn usage_json(&self) -> serde_json::Value {
        let completion = self.total_generated();
        let mut usage = serde_json::json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": self.prompt_tokens.saturating_add(completion),
        });
        if self.cached_tokens > 0 {
            usage["prompt_tokens_details"] = serde_json::json!({
                "cached_tokens": self.cached_tokens,
            });
        }
        usage
    }

    pub(crate) fn ember_json(&self) -> serde_json::Value {
        let mut ember = serde_json::json!({
            "cached_tokens": self.cached_tokens,
            "n": self.n,
            "pioneer_prefills": self.pioneer_prefills,
            "sibling_cache_hits": self.sibling_cache_hits,
        });
        if let Some(detail) = self.finish_detail {
            ember["finish_detail"] = serde_json::json!(detail);
        }
        ember
    }

    pub(crate) fn record_choice(&mut self, index: usize, mut choice: serde_json::Value) {
        if self.choices.get(index).is_some_and(Option::is_none) {
            if let Some(obj) = choice.as_object_mut() {
                obj.insert("index".to_string(), serde_json::json!(index));
            }
            self.choices[index] = Some(choice);
            self.finished += 1;
        }
    }

    pub(crate) fn note_lane_timing(
        &mut self,
        is_pioneer: bool,
        per_request: &RequestTiming,
        timing: &LaneTiming,
    ) {
        if !self.include_timings {
            return;
        }
        if is_pioneer && per_request.prefill_measured {
            self.prefill_measured = true;
            self.prefill_us = self.prefill_us.saturating_add(per_request.prefill_us);
        }
        if let Some(first) = timing.first {
            self.first_token = Some(self.first_token.map_or(first, |prev| prev.min(first)));
        }
        if let Some(last) = timing.last {
            self.last_token = Some(self.last_token.map_or(last, |prev| prev.max(last)));
        }
        self.itl_ms.extend_from_slice(&timing.itl_ms);
    }

    fn group_timings(&self) -> Option<super::timings::RequestTimings> {
        if !self.include_timings {
            return None;
        }
        let per_request = RequestTiming {
            prefill_us: self.prefill_us,
            prefill_measured: self.prefill_measured,
            ..RequestTiming::default()
        };
        let total_generated = self.total_generated();
        let timing = LaneTiming {
            seen: total_generated as usize,
            first: self.first_token,
            first_content: self.first_token,
            last: self.last_token,
            itl_ms: self.itl_ms.clone(),
        };
        Some(super::timings::RequestTimings::from_parts(
            &per_request,
            &timing,
            self.started,
            std::time::Instant::now(),
            self.prompt_tokens,
            self.cached_tokens,
            total_generated,
        ))
    }

    /// Assemble the buffered OpenAI `chat.completion` response with choices in
    /// ascending `0..n` index order and aggregated usage.
    pub(crate) fn buffered_response(&self) -> serde_json::Value {
        let choices: Vec<serde_json::Value> =
            self.choices.iter().filter_map(Option::clone).collect();
        let mut body = serde_json::json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": choices,
            "usage": self.usage_json(),
            "ember": self.ember_json(),
        });
        if self.deferred_prompt_token_ids {
            body["prompt_token_ids"] = serde_json::Value::Null;
        }
        if let Some(timings) = self.group_timings() {
            super::timings::attach_request_timings(&mut body, &timings);
        }
        body
    }

    /// Write the single terminal usage chunk (when `include_usage`) and `[DONE]`
    /// once all choices have completed.
    pub(crate) fn finish_stream(&self, out: &mut Vec<u8>) {
        let meta = ChunkMeta {
            id: self.id.clone(),
            model: self.model.clone(),
            created: self.created,
        };
        let usage = self.usage_json();
        let ember = self.ember_json();
        let timings = self.group_timings();
        super::wire::write_chat_group_stream_end_into(
            out,
            &meta,
            &usage,
            &ember,
            self.include_usage,
            timings.as_ref(),
        );
    }
}

/// Per-lane handle linking a [`Live`] choice lane back to its [`ChatGroupState`].
pub(crate) struct ChatChoiceLane {
    pub(crate) group: Rc<RefCell<ChatGroupState>>,
    pub(crate) index: usize,
    /// True only for choice 0, which prefills first and publishes the shared
    /// prompt checkpoint for sibling choices `1..n`.
    pub(crate) is_pioneer: bool,
}

/// Host state required to admit and settle a multi-choice chat lane. Implemented
/// by [`Serving`] and by the CPU integration tests over the real prefix cache
/// and snapshot ring.
pub(crate) trait ChatGroupHost {
    fn chat_group_model_id(&self) -> &str;
    fn chat_group_live_state_row(&self, slot: i64) -> i64;
    fn chat_group_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String>;
    fn chat_group_pages_per_request(&self) -> i64;
    fn chat_group_page_tokens(&self) -> usize;
    fn chat_group_exact_continue(&self) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn chat_group_prefix_admit(
        &mut self,
        lives: &[Live],
        slot: usize,
        input: &ChatInput,
        budget: u32,
        page_base: i64,
    ) -> Result<PrefixAdmission, PrefixNoRow>;
    fn chat_group_pool(&self) -> Option<&PagePool>;
    fn chat_group_evict_idle_prefixes_until(&mut self, _want_free: usize) -> usize {
        0
    }
    fn chat_group_clear_lease(&mut self, _lease: &mut ember_core::PageLease) {}
    fn chat_group_compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> Result<(Vec<i32>, ember_core::PageLease)>;
    fn chat_group_lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()>;
    fn chat_group_lane_page_ceiling(&self, slot: usize) -> Option<u64>;
    fn chat_group_active(&mut self) -> Option<ActiveRequests>;
    fn chat_group_lanes_at_admission(&self) -> u16 {
        0
    }
    fn chat_group_tokenizer(&self) -> &ember_core::Tokenizer;
    fn chat_group_cut_publishable(&self) -> bool {
        true
    }
    fn chat_group_fence_lane(&mut self, lane: &Live);
    fn chat_group_abandon_admission(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    );
    fn chat_group_abandon_prelaunch(
        &mut self,
        slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        let _ = slot;
        self.chat_group_abandon_admission(ticket, prefix_slot, snapshot_slot);
    }
    fn chat_group_abandon_lane(&mut self, lane: &mut Live);
    fn chat_group_settle_lane_prefix(&mut self, lane: &mut Live, is_pioneer: bool);
    fn chat_group_render_choice(
        &self,
        lane: &mut Live,
        elapsed: f64,
    ) -> Result<super::chat::ChatReply>;
    fn chat_group_record_answer(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        token: Option<&Arc<str>>,
    );
}

impl ChatGroupHost for Serving {
    fn chat_group_model_id(&self) -> &str {
        &self.model_id
    }

    fn chat_group_live_state_row(&self, slot: i64) -> i64 {
        self.live_state_slot(slot)
    }

    fn chat_group_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String> {
        self.completion_context_message(ids_len, budget, slot)
    }

    fn chat_group_pages_per_request(&self) -> i64 {
        self.pages_per_request()
    }

    fn chat_group_page_tokens(&self) -> usize {
        self.page_tokens
    }

    fn chat_group_exact_continue(&self) -> bool {
        self.exact_continue
    }

    fn chat_group_prefix_admit(
        &mut self,
        lives: &[Live],
        slot: usize,
        input: &ChatInput,
        budget: u32,
        page_base: i64,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let ownership = PrefixOwnership::Batch {
            lane: slot,
            max_batch: self.max_batch,
            page_rebinding_measured: true,
        };
        self.prefix_admit_with_salt(
            PrefixRoute::ChatCompletions,
            lives,
            slot,
            &input.ids,
            budget,
            input.streaming,
            input.reasoning_expected,
            &[],
            false,
            ownership,
            page_base,
            !self.world,
            input.cache_salt,
        )
    }

    fn chat_group_pool(&self) -> Option<&PagePool> {
        self.kv_pool.as_ref()
    }

    fn chat_group_evict_idle_prefixes_until(&mut self, want_free: usize) -> usize {
        self.evict_idle_prefixes_until(want_free)
    }

    fn chat_group_clear_lease(&mut self, lease: &mut ember_core::PageLease) {
        self.clear_lease_pages(lease);
    }

    fn chat_group_compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> Result<(Vec<i32>, ember_core::PageLease)> {
        self.compose_pool_pages(resume, admission)
    }

    fn chat_group_lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()> {
        self.lease_admission(lives, ids, budget, resume, ceiling)
    }

    fn chat_group_lane_page_ceiling(&self, slot: usize) -> Option<u64> {
        self.lane_page_ceiling(slot)
    }

    fn chat_group_active(&mut self) -> Option<ActiveRequests> {
        Some(ActiveRequests::enter(&self.metrics))
    }

    fn chat_group_lanes_at_admission(&self) -> u16 {
        active_lanes(&self.metrics)
    }

    fn chat_group_tokenizer(&self) -> &ember_core::Tokenizer {
        &self.tokenizer
    }

    fn chat_group_cut_publishable(&self) -> bool {
        self.can_keep_cut_checkpoint()
    }

    fn chat_group_fence_lane(&mut self, lane: &Live) {
        self.fence_prefetch_naming(lane);
    }

    fn chat_group_abandon_admission(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.prefix_abandon(ticket, prefix_slot, snapshot_slot);
    }

    fn chat_group_abandon_prelaunch(
        &mut self,
        slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.prefix_abandon_prelaunch_lane(slot, ticket, prefix_slot, snapshot_slot);
    }

    fn chat_group_abandon_lane(&mut self, lane: &mut Live) {
        self.abandon_lane_prefix(lane);
    }

    fn chat_group_settle_lane_prefix(&mut self, lane: &mut Live, is_pioneer: bool) {
        if lane.early_prefix_slot.is_some() || is_pioneer || lane.resume.prefix_len > 0 {
            self.publish_lane_prefix(lane);
        } else if lane.hit_refused {
            self.finish_prefix_refused(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        } else {
            self.prefix_finish_miss(lane.prefix_ticket.take(), false, lane.resume.snapshot_slot);
        }
    }

    fn chat_group_render_choice(
        &self,
        lane: &mut Live,
        elapsed: f64,
    ) -> Result<super::chat::ChatReply> {
        let native_config = lane.native.as_ref().map(|s| s.parser.shared_config());
        let reported_cached = lane.reported_cached_tokens();
        let usage_generated = lane.usage_generated();
        let mut reported_resume = lane.resume;
        reported_resume.prefix_len = reported_cached;
        let streamed = lane.streaming.then_some(super::chat::StreamedFinish {
            publication: &lane.publication,
            native: lane.native.as_mut(),
            reasoning_expected: lane.reasoning_expected,
            cached_stops: lane.publication.cached_stops.as_deref(),
        });
        let choice_id = match lane.chat_group.as_ref() {
            Some(choice) => format!("{}-c{}", lane.chunk.id, choice.index),
            None => lane.chunk.id.clone(),
        };
        super::chat::chat_reply_wire_streamed(
            self,
            &self.tokenizer,
            &lane.req,
            &choice_id,
            &lane.stamp,
            &lane.ids,
            &lane.out,
            &reported_resume,
            lane.stopped,
            lane.eos,
            usage_generated,
            None,
            &[],
            elapsed,
            &lane.media,
            native_config,
            lane.reasoning_expected,
            streamed,
            None,
        )
    }

    fn chat_group_record_answer(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        token: Option<&Arc<str>>,
    ) {
        record_answer(&mut self.metrics, prompt, completion, cached, 0, token);
    }
}

/// Admit one chat choice lane against `host` using the shared pre-tokenized
/// `input.ids` and per-choice `sampling.seed = base_seed.wrapping_add(index)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_chat_choice_with(
    host: &mut dyn ChatGroupHost,
    conn: NetConn,
    req: Arc<serde_json::Value>,
    input: &ChatInput,
    stamp: &RequestStamp,
    slot: usize,
    lives: &mut [Live],
    group: &Rc<RefCell<ChatGroupState>>,
    index: usize,
) -> Result<Live, CompletionGroupRefusal> {
    let budget = input.budget.max(1) as u32;
    let is_pioneer = index == 0;
    let mut sampling = input.sampling.clone();
    sampling.seed = sampling.seed.wrapping_add(index as u64);
    if let Some(message) = host.chat_group_context_message(input.ids.len(), input.budget, slot) {
        return Err(CompletionGroupRefusal::Context(message));
    }
    let page_base = slot as i64 * host.chat_group_pages_per_request();
    let admission = match host.chat_group_prefix_admit(lives, slot, input, budget, page_base) {
        Ok(admission) => admission,
        Err(PrefixNoRow) => {
            return Err(CompletionGroupRefusal::Capacity {
                message: "no snapshot row is currently available; retry after active \
                          requests finish"
                    .to_string(),
                code: "snapshot_capacity",
            });
        }
    };
    let mut resume = admission.resume;
    let prefix_ticket = admission.ticket;
    let prefix_view = admission.view;
    if let Some(miss) = input.prefix_requirement.check(
        resume.prefix_len,
        input.ids.len(),
        host.chat_group_page_tokens(),
        host.chat_group_exact_continue(),
    ) {
        host.chat_group_abandon_prelaunch(
            slot as i64,
            prefix_ticket,
            resume.prefix_slot,
            resume.snapshot_slot,
        );
        return Err(CompletionGroupRefusal::PrefixCacheMiss(miss));
    }
    let restored = resume.prefix_len / host.chat_group_page_tokens().max(1);
    let needed = page_count_for(host.chat_group_page_tokens(), input.ids.len(), budget)
        .saturating_sub(restored);
    host.chat_group_evict_idle_prefixes_until(needed);
    let mut pool_admission = match host.chat_group_pool() {
        Some(pool) => match kv_pool_lease_full_request_for(
            pool,
            host.chat_group_page_tokens(),
            input.ids.len(),
            budget,
            restored,
        ) {
            Ok(admission) => Some(admission),
            Err(error) => {
                host.chat_group_abandon_prelaunch(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(CompletionGroupRefusal::Capacity {
                    message: error.to_string(),
                    code: "kv_pool_exhausted",
                });
            }
        },
        None => None,
    };
    if let Some(pool_admit) = pool_admission.as_mut() {
        host.chat_group_clear_lease(&mut pool_admit.lease);
    }
    let (pages, pool_lease) = match pool_admission {
        Some(pool_admit) => match host.chat_group_compose_pool_pages(&resume, pool_admit) {
            Ok((pages, lease)) => (pages, Some(lease)),
            Err(error) => {
                host.chat_group_abandon_prelaunch(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(CompletionGroupRefusal::Server(error));
            }
        },
        None => {
            let ceiling = host.chat_group_lane_page_ceiling(slot);
            if let Err(error) =
                host.chat_group_lease_admission(lives, &input.ids, budget, &mut resume, ceiling)
            {
                host.chat_group_abandon_prelaunch(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(CompletionGroupRefusal::Context(error.to_string()));
            }
            (Vec::new(), None)
        }
    };
    {
        let mut state = group.borrow_mut();
        if is_pioneer {
            state.cached_tokens = resume.prefix_len as u64;
            if resume.prefix_len == 0 {
                state.pioneer_prefills += 1;
            }
        } else if resume.prefix_len > 0 {
            state.sibling_cache_hits += 1;
        } else {
            state.pioneer_prefills += 1;
        }
    }
    let (id, created) = {
        let state = group.borrow();
        (state.id.clone(), state.created)
    };
    let native = input
        .native
        .as_ref()
        .map(|config| NativeStream::new(Arc::clone(config), format!("{id}-c{index}")));
    let priority = priority_from_req(&req);
    Ok(Live {
        sink: LaneSink::new(conn).at_slot(slot as i64),
        lane_uid: crate::dual_mode::live::next_live_lane_uid(),
        req,
        reply: LaneReply::Chat,
        ids: Arc::clone(&input.ids),
        budget,
        eos: input.eos,
        holdback: TokenHoldback::new(&input.token_stops),
        token_stops: input.token_stops.clone(),
        sampling,
        out: Vec::new(),
        timing: LaneTiming::default(),
        logprobs: None,
        logprob_entries: Vec::new(),
        stream_logprobs: StreamLogprobs::default(),
        grammar: None,
        tool: false,
        native,
        packed_mask: None,
        reasoning_expected: input.reasoning_expected,
        cache_salt: input.cache_salt,
        logprob_answer_started: false,
        streaming: input.streaming,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: resume.prefix_len,
        session_boundary: input.session_boundary,
        own_session_boundary: input.own_session_boundary,
        replay_anchor: input.replay_anchor,
        structural_shared_boundary: input.structural_shared_boundary,
        dual_checkpoint: None,
        probed_trailing_anchor: None,
        suppressed_trailing_anchor: None,
        exact_end_ok: input.exact_end_ok,
        cold_reply_head: false,
        cold_shared_head: false,
        shared_head_pioneer: None,
        resume,
        prefix_ticket,
        hit_refused: false,
        prefix_view,
        pages,
        pool_lease,
        prefix_tag: 0,
        published_prefix_pages: 0,
        early_prefix_attempted: false,
        early_prefix_slot: None,
        slot: slot as i64,
        state_slot: host.chat_group_live_state_row(slot as i64),
        pending: -1,
        stopped: false,
        done: false,
        finish_detail: None,
        steps: 0,
        started: std::time::Instant::now(),
        stamp: stamp.clone(),
        chunk: ChunkMeta {
            id,
            model: host.chat_group_model_id().to_string(),
            created,
        },
        sent_role: false,
        reasoning_sent: 0,
        stream_keepalive: std::time::Duration::ZERO,
        include_usage: input.include_usage,
        include_timings: input.include_timings,
        continuous_usage_stats: input.continuous_usage_stats,
        stream_usage_sent: 0,
        completion: None,
        chat_group: Some(ChatChoiceLane {
            group: Rc::clone(group),
            index,
            is_pioneer,
        }),
        generated: 0,
        prefill: None,
        per_request: RequestTiming {
            cache_owner: admission.cache_owner,
            ..RequestTiming::default()
        },
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: admission.checkpoint_arm,
        host_origin: admission.host_origin,
        prefill_cohort: 1,
        failure: None,
        failure_bundle: None,
        lanes_at_admission: host.chat_group_lanes_at_admission(),
        session: None,
        images: Vec::new(),
        media: crate::modality::MediaSpans::default(),
        had_images: false,
        vision_feature_lease: None,
        sharded_kv_active: false,
        priority,
        active: host.chat_group_active(),
    })
}

/// Stream one delta for a multi-choice chat lane carrying `"index": choice.index`.
/// Marks the group cancelled on client disconnect.
pub(crate) fn stream_chat_group_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    let Some(choice) = live.chat_group.as_ref() else {
        return Ok(());
    };
    if !live.streaming || live.gone || choice.group.borrow().cancelled {
        return Ok(());
    }
    let choice_index = choice.index;
    let group = Rc::clone(&choice.group);
    let usage = {
        let mut state = group.borrow_mut();
        state.set_generated(choice_index, live.usage_generated());
        (state.include_usage && state.continuous_usage_stats).then(|| state.chat_usage())
    };
    if live.native.is_some() {
        let content_started = live
            .native
            .as_ref()
            .is_some_and(|native| native.content_started);
        let result = stream_native_delta(live, tokenizer, finalizing);
        if !content_started
            && live
                .native
                .as_ref()
                .is_some_and(|native| native.content_started)
        {
            live.timing.note_content_now();
        }
        if result
            .as_ref()
            .is_err_and(|e| e.downcast_ref::<ClientGone>().is_some())
        {
            group.borrow_mut().cancelled = true;
        }
        return result;
    }
    let stops: &[String] = live
        .publication
        .cached_stops
        .get_or_insert_with(|| stop_strings(&live.req));
    live.publication
        .visible
        .ingest_with_ends::<false>(tokenizer, &live.out, finalizing)?;
    let text = live.publication.visible.text();
    let answer = if live.reasoning_expected {
        live.publication
            .answer
            .update(tokenizer, &live.out, text, finalizing)?
    } else {
        AnswerState {
            start: 0,
            marker_seen: false,
            marker: None,
            pending_close: None,
        }
    };
    if live.reasoning_expected {
        let channel_seen = live.publication.answer.channel_open;
        let sent_before = live.sent;
        let mut frame = live.sink.frame();
        let result = super::render::publish_chat_reasoning_choice_with_cached_head_into(
            &mut frame,
            &mut live.publication.cached_head,
            choice_index,
            text,
            &live.chunk,
            stops,
            finalizing,
            answer,
            &live.publication.trimmed,
            channel_seen,
            &mut live.publication.stops,
            &mut live.reasoning_sent,
            &mut live.sent,
            &mut live.sent_role,
            usage,
        );
        if live.sent > sent_before {
            live.timing.note_content_now();
        }
        if frame.is_empty() {
            live.sink.recycle_frame(frame);
        } else if live
            .sink
            .send_frame(LaneReplyRoute::ChatDelta, frame)
            .is_err()
        {
            group.borrow_mut().cancelled = true;
            return Err(client_gone());
        }
        return result;
    }
    let (cut, ac_safe_end) = live
        .publication
        .stops
        .cut_and_safe_end(text, stops, finalizing, 0);
    let mut safe_end = cut.unwrap_or(text.len());
    if cut.is_none() && !stops.is_empty() {
        safe_end = ac_safe_end;
        if safe_end < live.sent {
            return Ok(());
        }
    }
    let delta = text.get(live.sent..safe_end).unwrap_or("");
    live.sent = safe_end;
    if delta.is_empty() {
        return Ok(());
    }
    let mut frame = live.sink.frame();
    super::wire::write_chat_choice_delta_with_cached_head_into(
        &mut frame,
        &mut live.publication.cached_head,
        &live.chunk,
        choice_index,
        "content",
        delta,
        !live.sent_role,
        usage,
    );
    live.sent_role = true;
    live.timing.note_content_now();
    if frame.is_empty() {
        live.sink.recycle_frame(frame);
    } else if live
        .sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .is_err()
    {
        group.borrow_mut().cancelled = true;
        return Err(client_gone());
    }
    Ok(())
}

/// Record one finished chat choice into `group`, streaming its choice finish
/// frame (or writing the complete buffered multi-choice response once all `n`
/// choices finish). Returns request-level `(prompt, completion, cached)` usage
/// once the final choice completes.
pub(crate) fn publish_chat_group_choice(
    conn: &mut NetConn,
    lane: &mut Live,
    group: &Rc<RefCell<ChatGroupState>>,
    resp: &serde_json::Value,
    tool_streamed: bool,
    deferred_prompt_token_ids: bool,
) -> Option<(usize, usize, usize)> {
    if lane.sink.is_held() {
        return None;
    }
    let (index, is_pioneer) = {
        let meta = lane.chat_group.as_ref()?;
        (meta.index, meta.is_pioneer)
    };
    let chunk = lane.chunk.clone();
    let generated = lane.usage_generated();
    let choice_obj = resp["choices"][0].clone();
    let mut state = group.borrow_mut();
    if state.cancelled {
        return None;
    }
    if deferred_prompt_token_ids {
        state.deferred_prompt_token_ids = true;
    }
    if let Some(detail) = lane.finish_detail {
        state.finish_detail.get_or_insert(detail);
    }
    state.set_generated(index, generated);
    state.note_lane_timing(is_pioneer, &lane.per_request, &lane.timing);
    state.record_choice(index, choice_obj);
    let complete = state.finished == state.n;
    let streaming = state.streaming;
    let stream_usage =
        (state.include_usage && state.continuous_usage_stats).then(|| state.chat_usage());
    if streaming {
        let mut frame = lane.sink.frame();
        super::wire::write_chat_choice_finish_into(
            &mut frame,
            resp,
            &chunk,
            index,
            lane.sent_role,
            tool_streamed,
            stream_usage,
        );
        if complete {
            state.finish_stream(&mut frame);
        }
        if frame.is_empty() {
            lane.sink.recycle_frame(frame);
        } else if lane
            .sink
            .send_frame(LaneReplyRoute::ChatFinal, frame)
            .is_err()
        {
            state.cancelled = true;
            return None;
        }
    } else if complete {
        let body = state.buffered_response();
        let prompt_ids = state
            .deferred_prompt_token_ids
            .then_some(lane.ids.as_slice());
        let wire = super::wire::serialize_chat_reply_body_with_logprobs(&body, prompt_ids, None);
        let cors = conn.cors_block();
        let bytes = http_response_bytes(
            "200 OK",
            &wire,
            conn.keep_alive,
            conn.head,
            conn.request_id.as_deref(),
            None,
            &cors,
        );
        conn.mark_started();
        if lane
            .sink
            .send_frame(LaneReplyRoute::ChatFinal, bytes)
            .is_err()
        {
            state.cancelled = true;
            return None;
        }
    }
    complete.then(|| {
        (
            state.prompt_tokens as usize,
            state.total_generated() as usize,
            state.cached_tokens as usize,
        )
    })
}

/// Render, settle, and publish one finished multi-choice chat lane through the
/// shared production finalization body.
pub(crate) fn finish_chat_choice_with(
    host: &mut dyn ChatGroupHost,
    conn: &mut NetConn,
    mut lane: Live,
    group: &Rc<RefCell<ChatGroupState>>,
) -> Result<()> {
    host.chat_group_fence_lane(&lane);
    if lane.sink.is_held() {
        return Err(anyhow::anyhow!(
            "a chat-group lane reached its finalizer while holding a world fact"
        ));
    }
    if let Some(error) = lane.failure.take() {
        host.chat_group_abandon_lane(&mut lane);
        return Err(error);
    }
    let is_pioneer = lane
        .chat_group
        .as_ref()
        .is_some_and(|choice| choice.is_pioneer);
    if lane.gone || group.borrow().cancelled {
        if lane.cut_keeps_checkpoint() && host.chat_group_cut_publishable() {
            host.chat_group_settle_lane_prefix(&mut lane, is_pioneer);
        } else {
            host.chat_group_abandon_lane(&mut lane);
        }
        return Ok(());
    }
    if lane.streaming {
        if let Err(error) = stream_chat_group_delta(&mut lane, host.chat_group_tokenizer(), true) {
            if error.downcast_ref::<ClientGone>().is_some() {
                lane.gone = true;
                group.borrow_mut().cancelled = true;
                if lane.cut_keeps_checkpoint() && host.chat_group_cut_publishable() {
                    host.chat_group_settle_lane_prefix(&mut lane, is_pioneer);
                } else {
                    host.chat_group_abandon_lane(&mut lane);
                }
                return Ok(());
            }
            host.chat_group_abandon_lane(&mut lane);
            return Err(error);
        }
    }
    let tool_streamed = lane.native.as_ref().is_some_and(|s| s.saw_tool);
    let elapsed = lane.started.elapsed().as_secs_f64();
    let mut reply = match host.chat_group_render_choice(&mut lane, elapsed) {
        Ok(reply) => reply,
        Err(error) => {
            host.chat_group_abandon_lane(&mut lane);
            return Err(error);
        }
    };
    if let Some(detail) = lane.finish_detail {
        reply.body["ember"]["finish_detail"] = serde_json::json!(detail);
    }
    trace_completion(&lane.chunk.id, &lane.out);
    host.chat_group_settle_lane_prefix(&mut lane, is_pioneer);
    let shared = lane
        .chat_group
        .as_ref()
        .map_or_else(|| Rc::clone(group), |choice| Rc::clone(&choice.group));
    if let Some((prompt, completion, cached)) = publish_chat_group_choice(
        conn,
        &mut lane,
        &shared,
        &reply.body,
        tool_streamed,
        reply.deferred_prompt_token_ids,
    ) {
        host.chat_group_record_answer(prompt, completion, cached, conn.token.as_ref());
    }
    Ok(())
}

/// Engine operations required by [`drive_chat_group`]. Implemented by [`Serving`]
/// for live serving and by deterministic CPU harnesses for unit tests.
pub(crate) trait ChatGroupOps {
    #[allow(clippy::too_many_arguments)]
    fn admit_chat_choice(
        &mut self,
        conn: NetConn,
        req: Arc<serde_json::Value>,
        input: &ChatInput,
        stamp: &RequestStamp,
        slot: usize,
        lives: &mut [Live],
        group: &Rc<RefCell<ChatGroupState>>,
        index: usize,
    ) -> Result<Live, CompletionGroupRefusal>;
    fn stage_chat_choices(&mut self, lanes: &mut [Live]) -> Result<()>;
    fn prepare_chat_choice(&mut self, lane: &mut Live) -> Result<()>;
    /// Immediately publish the pioneer lane's completed prompt checkpoint so
    /// sibling choices admitted next hit the prefix cache with zero recompute.
    fn publish_pioneer_prefix(&mut self, lane: &mut Live) -> bool;
    fn decode_chat_choices(&mut self, lives: &mut Vec<Live>, step: i64) -> Result<Vec<Live>>;
    fn finish_chat_choice(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &Rc<RefCell<ChatGroupState>>,
    ) -> Result<()>;
    fn release_chat_choices(&mut self, lanes: &mut [Live]);
    fn release_chat_choices_cut(&mut self, lanes: &mut [Live]);
    fn note_chat_group_offline(&mut self, id: &str, tokens: usize);
}

impl ChatGroupOps for Serving {
    fn admit_chat_choice(
        &mut self,
        conn: NetConn,
        req: Arc<serde_json::Value>,
        input: &ChatInput,
        stamp: &RequestStamp,
        slot: usize,
        lives: &mut [Live],
        group: &Rc<RefCell<ChatGroupState>>,
        index: usize,
    ) -> Result<Live, CompletionGroupRefusal> {
        admit_chat_choice_with(self, conn, req, input, stamp, slot, lives, group, index)
    }

    fn stage_chat_choices(&mut self, lanes: &mut [Live]) -> Result<()> {
        self.stage_batch(lanes)
    }

    fn prepare_chat_choice(&mut self, lane: &mut Live) -> Result<()> {
        self.prepare_live(lane, 1)
    }

    fn publish_pioneer_prefix(&mut self, lane: &mut Live) -> bool {
        self.publish_early_prefill_prefix(lane)
    }

    fn decode_chat_choices(&mut self, lives: &mut Vec<Live>, step: i64) -> Result<Vec<Live>> {
        self.decode_step(lives, step)
    }

    fn finish_chat_choice(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &Rc<RefCell<ChatGroupState>>,
    ) -> Result<()> {
        finish_chat_choice_with(self, conn, lane, group)
    }

    fn release_chat_choices(&mut self, lanes: &mut [Live]) {
        self.fence_completion_release();
        for lane in lanes.iter_mut() {
            self.abandon_lane_prefix(lane);
        }
    }

    fn release_chat_choices_cut(&mut self, lanes: &mut [Live]) {
        self.fence_completion_release();
        for lane in lanes.iter_mut() {
            self.settle_cut_lane(lane);
        }
    }

    fn note_chat_group_offline(&mut self, id: &str, tokens: usize) {
        note_offline_completion(&mut self.metrics, id, tokens);
    }
}

fn clone_lane_conn(conn: &NetConn) -> std::io::Result<NetConn> {
    let stream = conn.stream.try_clone()?;
    let mut lane_conn = NetConn::new(stream);
    lane_conn.direct = conn.direct.clone();
    lane_conn.cors_origin = conn.cors_origin.clone();
    lane_conn.token = conn.token.clone();
    Ok(lane_conn)
}

/// Drive a multi-choice `/v1/chat/completions` fan-out with pioneer-first
/// zero-recompute prefill sharing and lockstep batched decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_chat_group(
    ops: &mut dyn ChatGroupOps,
    conn: &mut NetConn,
    req: &Arc<serde_json::Value>,
    input: &ChatInput,
    stamp: &RequestStamp,
    group: &Rc<RefCell<ChatGroupState>>,
    max_batch: usize,
) -> Result<(), CompletionGroupFailure> {
    let n = group.borrow().n;
    let streaming = group.borrow().streaming;
    let mut pending: VecDeque<usize> = (0..n).collect();
    let mut header_started = false;
    let mut decode_steps = 0i64;
    let width = max_batch.max(1);
    let mut first_wave = true;

    while !pending.is_empty() {
        if group.borrow().cancelled {
            return Ok(());
        }
        if crate::serve::shutdown::requested() {
            return Err(CompletionGroupFailure::Error(shutdown::error()));
        }
        let mut lives: Vec<Live> = Vec::with_capacity(width.min(pending.len()));

        if first_wave {
            first_wave = false;
            // Wave 1 pioneer-first fan-out: prefill choice 0 once and publish
            // its prompt checkpoint before admitting siblings 1..width so every
            // sibling hits the prefix cache with zero prompt recompute.
            let pioneer_idx = pending.pop_front().expect("non-empty pending");
            let lane_conn = match clone_lane_conn(conn) {
                Ok(c) => c,
                Err(error) => return Err(CompletionGroupFailure::Error(error.into())),
            };
            let mut pioneer = match ops.admit_chat_choice(
                lane_conn,
                Arc::clone(req),
                input,
                stamp,
                0,
                &mut lives,
                group,
                pioneer_idx,
            ) {
                Ok(lane) => lane,
                Err(refusal) => return Err(CompletionGroupFailure::Refusal(refusal)),
            };
            if let Err(error) = ops.stage_chat_choices(std::slice::from_mut(&mut pioneer)) {
                ops.release_chat_choices(std::slice::from_mut(&mut pioneer));
                return Err(CompletionGroupFailure::Error(error));
            }
            if streaming && !header_started {
                if conn.begin_sse().is_err() {
                    ops.release_chat_choices(std::slice::from_mut(&mut pioneer));
                    ops.note_chat_group_offline(&group.borrow().id, 0);
                    return Ok(());
                }
                header_started = true;
            }
            let keepalive = if streaming {
                match conn.clone_writer() {
                    Ok(socket) => StreamKeepAlive::spawn_writer(
                        socket,
                        conn.keepalive_interval,
                        SSE_KEEPALIVE_FRAME,
                    ),
                    Err(_) => StreamKeepAlive::disabled(),
                }
            } else {
                StreamKeepAlive::disabled()
            };
            if let Err(error) = ops.prepare_chat_choice(&mut pioneer) {
                keepalive.pause();
                ops.release_chat_choices(std::slice::from_mut(&mut pioneer));
                return Err(CompletionGroupFailure::Error(error));
            }
            keepalive.pause();
            if pioneer.done {
                if let Err(error) = ops.finish_chat_choice(conn, pioneer, group) {
                    return Err(CompletionGroupFailure::Error(error));
                }
            } else {
                // Publish pioneer's prompt KV/state checkpoint immediately so
                // every sibling admitted below restores it with zero recompute.
                let _ = ops.publish_pioneer_prefix(&mut pioneer);
                lives.push(pioneer);
            }
            if group.borrow().cancelled {
                ops.release_chat_choices_cut(&mut lives);
                return Ok(());
            }
            // Admit remaining Wave-1 siblings into free slots alongside pioneer.
            let sibling_slots = width.saturating_sub(lives.len()).min(pending.len());
            if sibling_slots > 0 {
                let first_sibling_slot = lives.len();
                let mut admitted_siblings: Vec<Live> = Vec::with_capacity(sibling_slots);
                for offset in 0..sibling_slots {
                    let Some(choice_idx) = pending.pop_front() else {
                        break;
                    };
                    let lane_conn = match clone_lane_conn(conn) {
                        Ok(c) => c,
                        Err(error) => {
                            ops.release_chat_choices(&mut admitted_siblings);
                            ops.release_chat_choices(&mut lives);
                            if header_started {
                                return Ok(());
                            }
                            return Err(CompletionGroupFailure::Error(error.into()));
                        }
                    };
                    let slot = first_sibling_slot + offset;
                    let mut combined_slots: Vec<Live> = Vec::new();
                    std::mem::swap(&mut combined_slots, &mut lives);
                    combined_slots.append(&mut admitted_siblings);
                    let admit_res = ops.admit_chat_choice(
                        lane_conn,
                        Arc::clone(req),
                        input,
                        stamp,
                        slot,
                        &mut combined_slots,
                        group,
                        choice_idx,
                    );
                    let split_at = first_sibling_slot;
                    admitted_siblings = combined_slots.split_off(split_at);
                    lives = combined_slots;
                    match admit_res {
                        Ok(lane) => admitted_siblings.push(lane),
                        Err(CompletionGroupRefusal::Capacity { .. })
                            if !lives.is_empty() || !admitted_siblings.is_empty() =>
                        {
                            // Back-pressure gracefully to a later wave rather
                            // than aborting already-admitted Wave-1 lanes.
                            pending.push_front(choice_idx);
                            break;
                        }
                        Err(refusal) => {
                            ops.release_chat_choices(&mut admitted_siblings);
                            ops.release_chat_choices(&mut lives);
                            if header_started {
                                return Err(CompletionGroupFailure::Error(
                                    completion_refusal_error(refusal),
                                ));
                            }
                            return Err(CompletionGroupFailure::Refusal(refusal));
                        }
                    }
                }
                if !admitted_siblings.is_empty() {
                    if let Err(error) = ops.stage_chat_choices(&mut admitted_siblings) {
                        ops.release_chat_choices(&mut admitted_siblings);
                        ops.release_chat_choices(&mut lives);
                        return Err(CompletionGroupFailure::Error(error));
                    }
                    for lane in admitted_siblings.iter_mut() {
                        if let Err(error) = ops.prepare_chat_choice(lane) {
                            ops.release_chat_choices(&mut admitted_siblings);
                            ops.release_chat_choices(&mut lives);
                            return Err(CompletionGroupFailure::Error(error));
                        }
                    }
                    let (done_now, still_live): (Vec<Live>, Vec<Live>) =
                        admitted_siblings.into_iter().partition(|lane| lane.done);
                    let mut done_iter = done_now.into_iter();
                    while let Some(lane) = done_iter.next() {
                        if let Err(error) = ops.finish_chat_choice(conn, lane, group) {
                            let mut rest: Vec<Live> = done_iter.collect();
                            ops.release_chat_choices(&mut rest);
                            let mut still_live = still_live;
                            ops.release_chat_choices(&mut still_live);
                            ops.release_chat_choices(&mut lives);
                            return Err(CompletionGroupFailure::Error(error));
                        }
                    }
                    for mut sibling in still_live {
                        // Release any unused hot snapshot row on exact hits.
                        let _ = ops.publish_pioneer_prefix(&mut sibling);
                        lives.push(sibling);
                    }
                }
            }
        } else {
            // Subsequent waves (n > max_batch): every choice hits the cached
            // prompt prefix already stored by Wave 1.
            let take = width.min(pending.len());
            let mut wave_lanes: Vec<Live> = Vec::with_capacity(take);
            for slot in 0..take {
                let Some(choice_idx) = pending.pop_front() else {
                    break;
                };
                let lane_conn = match clone_lane_conn(conn) {
                    Ok(c) => c,
                    Err(error) => {
                        ops.release_chat_choices(&mut wave_lanes);
                        if header_started {
                            return Ok(());
                        }
                        return Err(CompletionGroupFailure::Error(error.into()));
                    }
                };
                match ops.admit_chat_choice(
                    lane_conn,
                    Arc::clone(req),
                    input,
                    stamp,
                    slot,
                    &mut wave_lanes,
                    group,
                    choice_idx,
                ) {
                    Ok(lane) => wave_lanes.push(lane),
                    Err(CompletionGroupRefusal::Capacity { .. }) if !wave_lanes.is_empty() => {
                        pending.push_front(choice_idx);
                        break;
                    }
                    Err(refusal) => {
                        ops.release_chat_choices(&mut wave_lanes);
                        if header_started {
                            return Err(CompletionGroupFailure::Error(completion_refusal_error(
                                refusal,
                            )));
                        }
                        return Err(CompletionGroupFailure::Refusal(refusal));
                    }
                }
            }
            if let Err(error) = ops.stage_chat_choices(&mut wave_lanes) {
                ops.release_chat_choices(&mut wave_lanes);
                return Err(CompletionGroupFailure::Error(error));
            }
            for lane in wave_lanes.iter_mut() {
                if let Err(error) = ops.prepare_chat_choice(lane) {
                    ops.release_chat_choices(&mut wave_lanes);
                    return Err(CompletionGroupFailure::Error(error));
                }
            }
            let (done_now, still_live): (Vec<Live>, Vec<Live>) =
                wave_lanes.into_iter().partition(|lane| lane.done);
            let mut done_iter = done_now.into_iter();
            while let Some(lane) = done_iter.next() {
                if let Err(error) = ops.finish_chat_choice(conn, lane, group) {
                    let mut rest: Vec<Live> = done_iter.collect();
                    ops.release_chat_choices(&mut rest);
                    let mut still_live = still_live;
                    ops.release_chat_choices(&mut still_live);
                    return Err(CompletionGroupFailure::Error(error));
                }
            }
            for mut lane in still_live {
                let _ = ops.publish_pioneer_prefix(&mut lane);
                lives.push(lane);
            }
        }

        // Lockstep batched decode across all live choices in this wave.
        loop {
            if lives.is_empty() || group.borrow().cancelled {
                break;
            }
            if crate::serve::shutdown::requested() {
                ops.release_chat_choices(&mut lives);
                return Err(CompletionGroupFailure::Error(shutdown::error()));
            }
            let done = match ops.decode_chat_choices(&mut lives, decode_steps) {
                Ok(done) => done,
                Err(error) => {
                    ops.release_chat_choices(&mut lives);
                    return Err(CompletionGroupFailure::Error(error));
                }
            };
            decode_steps += 1;
            let mut done_iter = done.into_iter();
            while let Some(lane) = done_iter.next() {
                if let Err(error) = ops.finish_chat_choice(conn, lane, group) {
                    let mut rest: Vec<Live> = done_iter.collect();
                    ops.release_chat_choices(&mut rest);
                    ops.release_chat_choices(&mut lives);
                    return Err(CompletionGroupFailure::Error(error));
                }
            }
        }
        if group.borrow().cancelled {
            ops.release_chat_choices_cut(&mut lives);
            return Ok(());
        }
    }
    Ok(())
}

impl Serving {
    /// Answer a pre-header chat-group refusal using the OpenAI chat error shape.
    fn reply_chat_group_refusal(
        &mut self,
        conn: &mut NetConn,
        refusal: CompletionGroupRefusal,
    ) -> Result<()> {
        match refusal {
            CompletionGroupRefusal::Protocol(error) => reply_protocol_error(
                conn,
                &mut self.metrics,
                WireProtocol::Chat,
                error.status,
                status_line(error.status),
                &error.message,
                error.code,
            ),
            CompletionGroupRefusal::Context(message) => reply_protocol_error(
                conn,
                &mut self.metrics,
                WireProtocol::Chat,
                400,
                "400 Bad Request",
                &message,
                Some("context_length_exceeded"),
            ),
            CompletionGroupRefusal::Capacity { message, code } => {
                reply_capacity_error(conn, &mut self.metrics, WireProtocol::Chat, &message, code)
            }
            CompletionGroupRefusal::PrefixCacheMiss(miss) => {
                reply_prefix_cache_miss(conn, &mut self.metrics, WireProtocol::Chat, miss)
            }
            CompletionGroupRefusal::Server(error) => {
                serve_err!("[  warn  ] chat group failed: {error:#}");
                reply_protocol_error(
                    conn,
                    &mut self.metrics,
                    WireProtocol::Chat,
                    500,
                    "500 Internal Server Error",
                    &safe_request_message(&error),
                    None,
                );
            }
        }
        Ok(())
    }

    /// Execute one multi-choice (`n > 1`) `/v1/chat/completions` request via
    /// pioneer-first zero-recompute prefill fan-out and batched decode waves.
    pub(crate) fn run_chat_group(
        &mut self,
        conn: &mut NetConn,
        req: serde_json::Value,
        input: ChatInput,
        stamp: &RequestStamp,
        n: usize,
    ) -> Result<()> {
        conn.keepalive_interval = self.sse_keepalive;
        if let Some(refusal) = chat_group_boot_refusal(
            self.rank_world().is_some_and(|world| world.degree() > 1),
            self.speculation(self.mtp_catalog.is_some() || self.mtp),
            self.contract,
        ) {
            return self.reply_chat_group_refusal(conn, refusal);
        }
        if let Some(error) = chat_group_request_refusal(&input) {
            return self.reply_chat_group_refusal(conn, CompletionGroupRefusal::Protocol(error));
        }
        for slot in 0..self.max_batch.max(1).min(n) {
            if let Some(message) =
                self.completion_context_message(input.ids.len(), input.budget, slot)
            {
                return self
                    .reply_chat_group_refusal(conn, CompletionGroupRefusal::Context(message));
            }
        }
        let (id, created) = stamp.request_id("chatcmpl");
        let mut group_state = ChatGroupState::new(
            id,
            created,
            self.model_id.clone(),
            n,
            input.ids.len() as u64,
            input.streaming,
            input.include_usage,
            input.continuous_usage_stats,
        );
        group_state.include_timings = input.include_timings;
        let group = Rc::new(RefCell::new(group_state));
        let req = Arc::new(req);
        let max_batch = self.max_batch;
        match drive_chat_group(self, conn, &req, &input, stamp, &group, max_batch) {
            Ok(()) => Ok(()),
            Err(CompletionGroupFailure::Refusal(refusal)) => {
                self.reply_chat_group_refusal(conn, refusal)
            }
            Err(CompletionGroupFailure::Error(error)) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::{
        declare_restore_graph, json_body, pair, pooled_hit_serving, read_reply, wire_tokenizer,
    };

    /// Real-cache CPU harness: runs the production `admit_chat_choice_with`,
    /// `publish_early_prefill_prefix`, `publish_lane_prefix`, `abandon_lane_prefix`,
    /// `finish_chat_choice_with`, and `drive_chat_group` over a real `Serving`
    /// prefix cache, KV page pool, and snapshot ring. Only CUDA launch steps
    /// (`stage`, `prepare`, `decode`) are simulated deterministically.
    struct RealChatGroupOps {
        serving: Serving,
        /// Per-choice scripted generated token sequences (index -> tokens).
        scripts: Vec<Vec<u32>>,
        /// Observed `(choice_index, slot, seed, resumed_prefix_len)` per admission.
        admissions: Vec<(usize, usize, u64, usize)>,
        /// Observed batch widths per decode step.
        decode_widths: Vec<usize>,
        /// Optional simulated capacity cap on simultaneous live lanes.
        live_cap: Option<usize>,
        /// Cancel the group on the first decode step.
        cancel_on_first_decode: bool,
        /// Count of released lanes.
        released: usize,
    }

    impl RealChatGroupOps {
        fn new(serving: Serving, scripts: Vec<Vec<u32>>) -> Self {
            Self {
                serving,
                scripts,
                admissions: Vec::new(),
                decode_widths: Vec::new(),
                live_cap: None,
                cancel_on_first_decode: false,
                released: 0,
            }
        }
    }

    impl ChatGroupOps for RealChatGroupOps {
        fn admit_chat_choice(
            &mut self,
            conn: NetConn,
            req: Arc<serde_json::Value>,
            input: &ChatInput,
            stamp: &RequestStamp,
            slot: usize,
            lives: &mut [Live],
            group: &Rc<RefCell<ChatGroupState>>,
            index: usize,
        ) -> Result<Live, CompletionGroupRefusal> {
            if self.live_cap.is_some_and(|cap| lives.len() >= cap) {
                return Err(CompletionGroupRefusal::Capacity {
                    message: "simulated kv pool full".to_string(),
                    code: "kv_pool_exhausted",
                });
            }
            let lane = admit_chat_choice_with(
                &mut self.serving,
                conn,
                req,
                input,
                stamp,
                slot,
                lives,
                group,
                index,
            )?;
            self.admissions
                .push((index, slot, lane.sampling.seed, lane.resume.prefix_len));
            Ok(lane)
        }

        fn stage_chat_choices(&mut self, lanes: &mut [Live]) -> Result<()> {
            self.serving.stage_batch(lanes)
        }

        fn prepare_chat_choice(&mut self, lane: &mut Live) -> Result<()> {
            let idx = lane.chat_group.as_ref().expect("chat group").index;
            // Simulate prompt prefill reaching the full storable prompt span.
            lane.cache_boundary = lane.ids.len();
            if let Some(script) = self.scripts.get(idx) {
                if let Some(&first_tok) = script.first() {
                    lane.out.push(first_tok);
                    lane.generated += 1;
                    lane.timing.note(lane.out.len(), std::time::Instant::now());
                    if lane.streaming {
                        let _ = stream_chat_group_delta(lane, &self.serving.tokenizer, false);
                    }
                    if script.len() == 1 || lane.generated >= lane.budget as usize {
                        lane.stopped = script.len() == 1;
                        lane.done = true;
                    }
                } else {
                    lane.stopped = true;
                    lane.done = true;
                }
            } else {
                lane.done = true;
            }
            Ok(())
        }

        fn publish_pioneer_prefix(&mut self, lane: &mut Live) -> bool {
            self.serving.publish_early_prefill_prefix(lane)
        }

        fn decode_chat_choices(&mut self, lives: &mut Vec<Live>, _step: i64) -> Result<Vec<Live>> {
            self.decode_widths.push(lives.len());
            if self.cancel_on_first_decode {
                if let Some(first) = lives.first() {
                    if let Some(cg) = first.chat_group.as_ref() {
                        cg.group.borrow_mut().cancelled = true;
                    }
                }
                return Ok(Vec::new());
            }
            let mut still_live = Vec::with_capacity(lives.len());
            let mut finished = Vec::new();
            for mut lane in lives.drain(..) {
                let idx = lane.chat_group.as_ref().expect("chat group").index;
                let step_i = lane.out.len();
                if let Some(&tok) = self.scripts.get(idx).and_then(|s| s.get(step_i)) {
                    lane.out.push(tok);
                    lane.generated += 1;
                    lane.timing.note(lane.out.len(), std::time::Instant::now());
                    if lane.streaming {
                        let _ = stream_chat_group_delta(&mut lane, &self.serving.tokenizer, false);
                    }
                }
                let script_len = self.scripts.get(idx).map_or(0, Vec::len);
                if lane.out.len() >= script_len || lane.generated >= lane.budget as usize {
                    lane.stopped =
                        lane.out.len() >= script_len && lane.generated < lane.budget as usize;
                    lane.done = true;
                    finished.push(lane);
                } else {
                    still_live.push(lane);
                }
            }
            *lives = still_live;
            Ok(finished)
        }

        fn finish_chat_choice(
            &mut self,
            conn: &mut NetConn,
            lane: Live,
            group: &Rc<RefCell<ChatGroupState>>,
        ) -> Result<()> {
            finish_chat_choice_with(&mut self.serving, conn, lane, group)
        }

        fn release_chat_choices(&mut self, lanes: &mut [Live]) {
            self.released += lanes.len();
            for lane in lanes.iter_mut() {
                self.serving.abandon_lane_prefix(lane);
            }
        }

        fn release_chat_choices_cut(&mut self, lanes: &mut [Live]) {
            self.released += lanes.len();
            for lane in lanes.iter_mut() {
                let is_pioneer = lane.chat_group.as_ref().is_some_and(|c| c.is_pioneer);
                if lane.cut_keeps_checkpoint() {
                    self.serving.chat_group_settle_lane_prefix(lane, is_pioneer);
                } else {
                    self.serving.abandon_lane_prefix(lane);
                }
            }
        }

        fn note_chat_group_offline(&mut self, id: &str, tokens: usize) {
            note_offline_completion(&mut self.serving.metrics, id, tokens);
        }
    }

    fn test_chat_input(prompt_len: usize, streaming: bool, include_usage: bool) -> ChatInput {
        let sampling = ember_core::stage::Sampling {
            seed: 100,
            ..Default::default()
        };
        ChatInput {
            ids: Arc::new((0..prompt_len).map(|i| (i % 5 + 1) as u32).collect()),
            budget: 8,
            eos: EosPolicy::default(),
            token_stops: Vec::new(),
            sampling,
            logprobs: None,
            grammar: None,
            packed_grammar: None,
            tool: false,
            native: None,
            reasoning_expected: false,
            session_boundary: prompt_len,
            own_session_boundary: prompt_len,
            replay_anchor: 0,
            structural_shared_boundary: 0,
            exact_end_ok: true,
            shared_head: false,
            images: Vec::new(),
            audio: None,
            media: crate::modality::MediaSpans::default(),
            streaming,
            include_usage,
            include_timings: false,
            continuous_usage_stats: false,
            test: TestControls::default(),
            cache_salt: None,
            prefix_requirement: PrefixRequirement::default(),
            n: 1,
        }
    }

    fn test_serving_with_real_cache(max_batch: usize) -> Serving {
        let mut serving = pooled_hit_serving(4, 16);
        declare_restore_graph(&mut serving);
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        serving.tokenizer = Arc::new(wire_tokenizer());
        serving.max_batch = max_batch;
        serving.contract = true;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving
    }

    #[test]
    fn chat_n_validation_and_boot_request_refusals() {
        for bad in [
            serde_json::json!({"messages": [], "n": 0}),
            serde_json::json!({"messages": [], "n": -2}),
            serde_json::json!({"messages": [], "n": 129}),
        ] {
            let errs = request_control_errors(&bad);
            assert!(!errs.is_empty(), "expected refusal for {bad}");
        }
        for ok in [
            serde_json::json!({"messages": []}),
            serde_json::json!({"messages": [], "n": null}),
            serde_json::json!({"messages": [], "n": 1}),
            serde_json::json!({"messages": [], "n": 4}),
            serde_json::json!({"messages": [], "n": 128}),
        ] {
            let errs = request_control_errors(&ok);
            assert!(errs.is_empty(), "unexpected error for {ok}: {errs:?}");
        }
        assert_eq!(request_chat_n(&serde_json::json!({})), 1);
        assert_eq!(request_chat_n(&serde_json::json!({"n": 5})), 5);

        assert!(chat_group_boot_refusal(true, Speculation::Off, true).is_some());
        assert!(chat_group_boot_refusal(false, Speculation::On, true).is_some());
        assert!(chat_group_boot_refusal(false, Speculation::Only, true).is_some());
        assert!(chat_group_boot_refusal(false, Speculation::Off, false).is_some());
        assert!(chat_group_boot_refusal(false, Speculation::Off, true).is_none());

        let mut input = test_chat_input(8, false, false);
        assert!(!input.has_grammar());
        assert!(chat_group_request_refusal(&input).is_none());

        let tok = std::sync::Arc::new(
            ember_core::Tokenizer::from_json(
                br#"{
                  "version":"1.0",
                  "added_tokens":[],
                  "model":{"vocab":{"{":1,"}":2,"\"":3,":":4,",":5,"a":6,"0":7," ":8,"<eos>":9},"merges":[]}
                }"#,
            )
            .expect("tiny grammar tokenizer"),
        );
        let words = tok.id_bound().div_ceil(32);
        let eng = ember_core::grammar::GrammarEngine::from_tokenizer(&tok, &[9], words)
            .expect("grammar engine");
        let packed = crate::grammar_serve::compile_speculative_grammar(
            &eng,
            serde_json::json!({"type": "object"}),
        )
        .expect("packed grammar");
        input.packed_grammar = Some(packed);
        assert!(input.has_grammar());
        assert!(input.try_clone_without_grammar().is_none());
        assert!(
            chat_group_request_refusal(&input).is_some(),
            "packed_grammar must be refused on n > 1 identically to dense grammar"
        );
        input.packed_grammar = None;

        input.logprobs = Some(ChatLogprobRequest {
            plan: ember_core::logprobs::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        assert!(chat_group_request_refusal(&input).is_some());
    }

    #[test]
    fn zero_recompute_pioneer_fanout_hits_prefix_cache_for_all_siblings() {
        // 8-token prompt (2 pages at page_tokens=4), n=4 choices, max_batch=4.
        // Choice 0 prefills once and publishes early; choices 1..3 MUST hit
        // the cached 8-token prefix with ZERO prompt recompute and decode in
        // lockstep alongside choice 0.
        let serving = test_serving_with_real_cache(4);
        let scripts = vec![
            vec![1, 2],    // choice 0: "hi there"
            vec![4, 5, 2], // choice 1: "helloworld there"
            vec![4],       // choice 2: "hello" (finishes on token 0!)
            vec![1, 5],    // choice 3: "hiworld"
        ];
        let mut ops = RealChatGroupOps::new(serving, scripts);
        let req = Arc::new(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 4,
            "seed": 100
        }));
        let input = test_chat_input(8, false, false);
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.abc\n");
        let group = Rc::new(RefCell::new(ChatGroupState::new(
            "chatcmpl-n4".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            4,
            8,
            false,
            false,
            false,
        )));
        let (mut conn, client) = pair();
        let res = drive_chat_group(&mut ops, &mut conn, &req, &input, &stamp, &group, 4);
        assert!(res.is_ok(), "chat group must succeed");

        // Zero-recompute invariant: choice 0 missed (0), choices 1..3 ALL hit (8)!
        assert_eq!(
            ops.admissions,
            vec![
                (0, 0, 100, 0),
                (1, 1, 101, 8),
                (2, 2, 102, 8),
                (3, 3, 103, 8),
            ],
            "pioneer prefills once; all 3 siblings restore 8 cached prompt tokens with unique seeds"
        );
        // Lockstep decode: choice 2 finished on token 0, so choices 0, 1, 3 decoded together!
        assert_eq!(
            ops.decode_widths[0], 3,
            "pioneer + live siblings decode together"
        );
        assert_eq!(ops.serving.prefix_hook.open_tickets(), 0);
        assert!(ops.serving.reserved_snapshots.is_empty());
        assert_eq!(ops.released, 0);

        drop(conn);
        let body = json_body(&read_reply(client));
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
        for i in 0..4 {
            assert_eq!(body["choices"][i]["index"], i as u64);
            assert_eq!(body["choices"][i]["message"]["role"], "assistant");
        }
        assert_eq!(body["choices"][0]["message"]["content"], "hi there");
        assert_eq!(body["choices"][1]["message"]["content"], "helloworld there");
        assert_eq!(body["choices"][2]["message"]["content"], "hello");
        assert_eq!(body["choices"][3]["message"]["content"], "hiworld");
        // Prompt billed once (8), completion summed across all 4 choices (2+3+1+2 = 8).
        assert_eq!(body["usage"]["prompt_tokens"], 8);
        assert_eq!(body["usage"]["completion_tokens"], 8);
        assert_eq!(body["usage"]["total_tokens"], 16);
        assert_eq!(body["ember"]["pioneer_prefills"], 1);
        assert_eq!(body["ember"]["sibling_cache_hits"], 3);
    }

    #[test]
    fn multi_wave_and_backpressure_share_pioneer_prefix_across_all_waves() {
        // n=5 choices with max_batch=4, but simulated live_cap=2 forces
        // graceful back-pressure into 3 waves (2 + 2 + 1) without failing.
        let serving = test_serving_with_real_cache(4);
        let scripts = vec![vec![1, 2], vec![3, 4], vec![1, 5], vec![3, 2], vec![4, 5]];
        let mut ops = RealChatGroupOps::new(serving, scripts);
        ops.live_cap = Some(2);
        let req = Arc::new(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 5
        }));
        let input = test_chat_input(8, false, false);
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 2.def\n");
        let group = Rc::new(RefCell::new(ChatGroupState::new(
            "chatcmpl-n5".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            5,
            8,
            false,
            false,
            false,
        )));
        let (mut conn, client) = pair();
        assert!(drive_chat_group(&mut ops, &mut conn, &req, &input, &stamp, &group, 4).is_ok());
        assert_eq!(ops.admissions.len(), 5);
        assert_eq!(ops.admissions[0].3, 0, "pioneer cold prefill");
        for adm in &ops.admissions[1..] {
            assert_eq!(
                adm.3, 8,
                "every sibling across every wave hits 8 cached tokens"
            );
        }
        assert_eq!(ops.serving.prefix_hook.open_tickets(), 0);
        assert!(ops.serving.reserved_snapshots.is_empty());

        drop(conn);
        let body = json_body(&read_reply(client));
        assert_eq!(body["choices"].as_array().map(Vec::len), Some(5));
        for i in 0..5 {
            assert_eq!(body["choices"][i]["index"], i as u64);
        }
        assert_eq!(body["ember"]["pioneer_prefills"], 1);
        assert_eq!(body["ember"]["sibling_cache_hits"], 4);
        assert_eq!(body["usage"]["completion_tokens"], 10);
    }

    #[test]
    fn streaming_multi_choice_emits_indexed_deltas_single_usage_and_done() {
        let serving = test_serving_with_real_cache(4);
        let scripts = vec![vec![1, 2], vec![4, 5], vec![4]];
        let mut ops = RealChatGroupOps::new(serving, scripts);
        let req = Arc::new(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
            "stream": true,
            "stream_options": {"include_usage": true}
        }));
        let input = test_chat_input(8, true, true);
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 3.ghi\n");
        let group = Rc::new(RefCell::new(ChatGroupState::new(
            "chatcmpl-s3".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            3,
            8,
            true,
            true,
            false,
        )));
        let (mut conn, client) = pair();
        assert!(drive_chat_group(&mut ops, &mut conn, &req, &input, &stamp, &group, 4).is_ok());
        drop(conn);
        let reply = read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
        assert_eq!(
            reply.matches("data: [DONE]\n\n").count(),
            1,
            "exactly one [DONE] terminator"
        );
        let (_, body) = reply.split_once("\r\n\r\n").expect("SSE body");
        let frames: Vec<serde_json::Value> = body
            .split("\n\n")
            .filter_map(|f| f.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).expect("valid frame JSON"))
            .collect();
        let mut text_by_choice = vec![String::new(); 3];
        let mut role_by_choice = vec![false; 3];
        let mut finish_by_choice = vec![None; 3];
        let mut usage_frames = 0usize;
        for frame in &frames {
            let choices = frame["choices"].as_array().expect("choices array");
            if choices.is_empty() {
                usage_frames += 1;
                assert_eq!(frame["usage"]["prompt_tokens"], 8);
                assert_eq!(frame["usage"]["completion_tokens"], 5);
                continue;
            }
            assert_eq!(choices.len(), 1);
            let idx = choices[0]["index"].as_u64().expect("index") as usize;
            if choices[0]["delta"]["role"].as_str() == Some("assistant") {
                role_by_choice[idx] = true;
            }
            if let Some(piece) = choices[0]["delta"]["content"].as_str() {
                text_by_choice[idx].push_str(piece);
            }
            if let Some(reason) = choices[0]["finish_reason"].as_str() {
                finish_by_choice[idx] = Some(reason.to_string());
            }
        }
        assert_eq!(usage_frames, 1, "exactly one aggregated usage frame");
        assert_eq!(role_by_choice, vec![true, true, true]);
        assert_eq!(
            text_by_choice,
            vec!["hi there", "helloworld", "hello"],
            "reconstructed per-choice content"
        );
        assert!(finish_by_choice.iter().all(Option::is_some));
    }

    #[test]
    fn cancellation_releases_live_lanes_and_writes_no_buffered_body() {
        let serving = test_serving_with_real_cache(4);
        let scripts = vec![vec![1, 2], vec![3, 4]];
        let mut ops = RealChatGroupOps::new(serving, scripts);
        ops.cancel_on_first_decode = true;
        let req = Arc::new(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2
        }));
        let input = test_chat_input(8, false, false);
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 4.jkl\n");
        let group = Rc::new(RefCell::new(ChatGroupState::new(
            "chatcmpl-c2".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            2,
            8,
            false,
            false,
            false,
        )));
        let (mut conn, client) = pair();
        assert!(drive_chat_group(&mut ops, &mut conn, &req, &input, &stamp, &group, 4).is_ok());
        assert_eq!(ops.released, 2);
        assert_eq!(ops.serving.prefix_hook.open_tickets(), 0);
        assert!(ops.serving.reserved_snapshots.is_empty());
        drop(conn);
        assert_eq!(read_reply(client), "");
    }

    #[test]
    fn return_token_ids_and_finish_detail_propagate_on_buffered_multi_choice() {
        let serving = test_serving_with_real_cache(2);
        let scripts = vec![vec![1], vec![4]];
        let mut ops = RealChatGroupOps::new(serving, scripts);
        let req = Arc::new(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "return_token_ids": true
        }));
        let input = test_chat_input(8, false, false);
        let expected_ids = input.ids.as_ref().clone();
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 5.mno\n");
        let group = Rc::new(RefCell::new(ChatGroupState::new(
            "chatcmpl-ids2".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            2,
            8,
            false,
            false,
            false,
        )));
        group.borrow_mut().finish_detail = Some("kv_pool_pages_exhausted");
        let (mut conn, client) = pair();
        assert!(drive_chat_group(&mut ops, &mut conn, &req, &input, &stamp, &group, 2).is_ok());
        drop(conn);
        let body = json_body(&read_reply(client));
        assert_eq!(body["prompt_token_ids"], serde_json::json!(expected_ids));
        assert_eq!(body["ember"]["finish_detail"], "kv_pool_pages_exhausted");
    }
}
