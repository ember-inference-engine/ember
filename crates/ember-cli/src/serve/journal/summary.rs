use super::Journal;
use crate::serve_log::{RequestRecord, RequestShape};
use serde::Serialize;

/// Observations at rank-zero finalization, not a claim that a remote client
/// received the tail. World-front transport has its own observation.
#[derive(Serialize)]
struct Summary {
    request_id: String,
    model: String,
    session: Option<String>,
    prompt_tokens: u64,
    cached_tokens: u64,
    prefilled_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    queue_us: u64,
    prefill_us: Option<u64>,
    ttft_us: Option<u64>,
    first_content_us: Option<u64>,
    decode_us: u64,
    lanes_at_admission: u16,
    lanes_at_finish: u16,
    join_runnable: usize,
    width_min: u16,
    width_max: u16,
    gate_degrades: u32,
    gate_degrade_reason: Option<&'static str>,
    tool_calls: u32,
    tool_calls_parsed: u32,
    finish_reason: String,
    status: u16,
    error_class: Option<String>,
    stream_cut: bool,
    shape: RequestShape,
}

impl Journal {
    pub(crate) fn record_summary(&self, r: &RequestRecord<'_>) {
        if r.internal {
            return;
        }
        let e = &r.extras;
        self.submit(
            "request",
            Summary {
                request_id: r.id.to_owned(),
                model: e.model.to_owned(),
                session: e.session.map(str::to_owned),
                prompt_tokens: r.prompt,
                cached_tokens: r.cached,
                prefilled_tokens: r.prefill,
                completion_tokens: r.out,
                reasoning_tokens: e.reasoning,
                queue_us: r.queue_us,
                // Presence, not a zero test: a measured sub-microsecond span is
                // still a measurement, and an unmeasured path must read null.
                prefill_us: r.prefill_measured.then_some(r.prefill_us),
                ttft_us: r.ttft_measured.then_some(r.ttft_us),
                first_content_us: r.first_content_measured.then_some(r.first_content_us),
                decode_us: r.decode_us,
                lanes_at_admission: e.lanes_at_admission,
                lanes_at_finish: e.lanes_at_finish,
                join_runnable: r.join_runnable,
                width_min: r.width_min,
                width_max: r.width_max,
                gate_degrades: r.gate_degrades,
                gate_degrade_reason: r.gate_degrade_reason.map(|r| r.token()),
                tool_calls: e.tool_calls,
                tool_calls_parsed: e.tool_calls_parsed,
                finish_reason: r.finish.to_owned(),
                status: e.status,
                error_class: e.error_class.map(str::to_owned),
                stream_cut: e.stream_cut,
                shape: e.shape,
            },
        );
    }
}
