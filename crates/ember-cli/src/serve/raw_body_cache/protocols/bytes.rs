//! Accounted host-byte totals for the Responses/Messages protocol caches.

use super::super::{MAX_MESSAGES_TOTAL_BYTES, MAX_TOOLS_TOTAL_BYTES};
use super::{ProtocolCacheState, MAX_PROTOCOL_SHELL_TOTAL_BYTES};

/// Accounted host bytes held by the byte-budgeted Responses/Messages protocol caches.
///
/// The count-capped `shared_responses_instructions` and `shared_messages_systems`
/// side lists are intentionally excluded: their `Arc<[u8]>` slices are already
/// charged inside `responses_inputs` and `messages_api` entry charges, and those
/// side lists are absent from `limit_bytes`. Comparing only byte-budgeted pools
/// prevents double-counting and preserves `total_bytes <= limit_bytes`.
pub(super) fn total_bytes(cache: &ProtocolCacheState) -> usize {
    cache
        .responses_inputs
        .total_bytes()
        .saturating_add(cache.responses_tools_bytes)
        .saturating_add(cache.messages_api.total_bytes())
        .saturating_add(cache.protocol_shells_bytes)
}

/// Sum of the per-list protocol byte budgets.
pub(super) fn limit_bytes(_cache: &ProtocolCacheState) -> usize {
    MAX_MESSAGES_TOTAL_BYTES
        .saturating_mul(2)
        .saturating_add(MAX_TOOLS_TOTAL_BYTES)
        .saturating_add(MAX_PROTOCOL_SHELL_TOTAL_BYTES)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::super::{record_chat_raw_body_from_full, ChatInputRawOutcome};
    use super::super::tests::{
        admit_messages_full_and_record, admit_responses_full_and_record, family_serving,
    };
    use crate::serve::{chat_input_with_raw, RequestStamp};

    #[test]
    fn populated_shared_prefix_caches_do_not_double_count_and_stay_within_limit() {
        let serving = family_serving("dsv41");
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.91\r\n");
        let shared_preamble =
            "You are a DeepSeek V4.1 systems engineer. Follow strict verification.\n".repeat(40);

        // 1. Populate chat messages LRU + chat shared_systems side list.
        let chat_body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "max_tokens": 16,
            "messages": [
                {"role": "system", "content": shared_preamble},
                {"role": "user", "content": "Inspect alpha.rs"}
            ]
        }))
        .unwrap();
        let chat_val: serde_json::Value = serde_json::from_slice(&chat_body).unwrap();
        let ChatInputRawOutcome::Admitted(chat_in, chat_hint) = chat_input_with_raw(
            &serving,
            &serving.tokenizer,
            &chat_val,
            "/v1/chat/completions",
            None,
            true,
        )
        .unwrap() else {
            panic!("chat full path must admit");
        };
        record_chat_raw_body_from_full(
            &serving.raw_body_cache,
            &chat_body,
            &chat_val,
            chat_hint.as_ref().expect("chat raw hint"),
            &chat_in,
            false,
        );

        // 2. Populate Responses LRU + shared_responses_instructions side list.
        let resp_body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": shared_preamble,
            "input": [{"role": "user", "content": "Inspect beta.rs"}],
            "max_output_tokens": 32,
            "stream": true
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &resp_body, &stamp).unwrap();

        // 3. Populate Messages API LRU + shared_messages_systems side list.
        let msg_body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "max_tokens": 32,
            "system": shared_preamble,
            "messages": [{"role": "user", "content": "Inspect gamma.rs"}]
        }))
        .unwrap();
        admit_messages_full_and_record(&serving, &serving.tokenizer, &msg_body, &stamp, false)
            .unwrap();

        let raw = serving.raw_body_cache.live_bytes();
        let prompt = serving.prompt_tokens.lock().unwrap().live_bytes();

        let guard = serving
            .raw_body_cache
            .state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            !guard.shared_systems.is_empty(),
            "fixture must populate chat shared_systems"
        );
        assert!(
            !guard.protocols.shared_responses_instructions.is_empty(),
            "fixture must populate shared_responses_instructions"
        );
        assert!(
            !guard.protocols.shared_messages_systems.is_empty(),
            "fixture must populate shared_messages_systems"
        );

        let expected_charged = (guard.messages.total_bytes() as u64)
            .saturating_add(guard.tools_bytes as u64)
            .saturating_add(guard.controls_shells_bytes as u64)
            .saturating_add(guard.protocols.responses_inputs.total_bytes() as u64)
            .saturating_add(guard.protocols.responses_tools_bytes as u64)
            .saturating_add(guard.protocols.messages_api.total_bytes() as u64)
            .saturating_add(guard.protocols.protocol_shells_bytes as u64);
        let shared_side_list_bytes = guard
            .shared_systems
            .iter()
            .map(|e| e.raw_inner.len() as u64)
            .chain(
                guard
                    .protocols
                    .shared_responses_instructions
                    .iter()
                    .map(|e| e.raw_instructions.len() as u64),
            )
            .chain(
                guard
                    .protocols
                    .shared_messages_systems
                    .iter()
                    .map(|e| e.raw_system.len() as u64),
            )
            .sum::<u64>();
        assert!(shared_side_list_bytes > 0);
        assert_eq!(raw.total_bytes, expected_charged);
        assert!(raw.total_bytes > 0);
        assert!(raw.total_bytes <= raw.limit_bytes);
        assert!(prompt.total_bytes > 0);
        assert!(prompt.total_bytes <= prompt.limit_bytes);
    }
}
