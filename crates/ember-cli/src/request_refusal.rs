//! Public messages for rejected request controls.
//!
//! The validator in `serve.rs` owns rejection behavior. This module only makes
//! its internally generated messages safe and unambiguous at the HTTP boundary.
//! In particular, paired controls must name the key that was actually sent, and
//! documentation references or request-provided names must not smuggle host
//! details into the response.

use serde_json::Value;

const GENERIC: &str = "invalid request control";

/// Convert request-control validation errors to stable public messages.
///
/// The input must come from the request validator, not from an arbitrary
/// `anyhow::Error`. Known messages retain their wording. Unknown messages are
/// reduced to their request key rather than echoed, so a future internal error
/// cannot accidentally disclose a path, URL, secret, or address. The vector and
/// its order are preserved; the serve seam therefore keeps its existing 400
/// `invalid_request` behavior.
pub fn public_control_messages(req: &Value, mut errors: Vec<String>) -> Vec<String> {
    for error in &mut errors {
        *error = public_control_message(req, std::mem::take(error));
    }
    errors
}

fn public_control_message(req: &Value, message: String) -> String {
    // These two legacy messages each cover a pair of controls. Consult the
    // request instead of guessing from the shared text. A single message names
    // both keys when both were sent, preserving one error per validator branch.
    if message.starts_with("logprobs are not served by any package today") {
        return paired_message(
            req,
            "logprobs",
            "top_logprobs",
            "log probabilities are not supported by this build",
        );
    }
    if message.starts_with("tools are not implemented yet:") {
        return paired_message(
            req,
            "tools",
            "tool_choice",
            "tool calling is not supported by this build",
        );
    }

    // Rebuild numeric messages from typed JSON values instead of echoing text.
    if message.starts_with("n = ") {
        if let Some(n) = req.get("n").and_then(Value::as_i64) {
            return format!("n = {n}: this server answers one completion per request");
        }
    }
    for name in ["max_tokens", "max_completion_tokens"] {
        if message
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with(" must be a positive integer"))
        {
            return format!("{name} must be a positive integer; choose a value greater than zero");
        }
    }

    if message.starts_with("stream_options.") {
        return stream_option_message(&message);
    }

    // Exact static reasons and the small type-error grammar contain no request
    // values. Everything else takes the conservative fallback below.
    if is_static_message(&message) || is_type_message(req, &message) {
        return message;
    }
    fallback(req, &message)
}

fn present_non_null(req: &Value, name: &str) -> bool {
    req.get(name).is_some_and(|value| !value.is_null())
}

fn paired_message(req: &Value, first: &str, second: &str, reason: &str) -> String {
    match (present_non_null(req, first), present_non_null(req, second)) {
        (true, false) => format!("{first}: {reason}"),
        (false, true) => format!("{second}: {reason}"),
        (true, true) => format!("{first}, {second}: {reason}"),
        // The validator cannot produce the legacy message without an active
        // control. Do not invent an offender if a caller violates that contract.
        (false, false) => GENERIC.to_string(),
    }
}

fn stream_option_message(message: &str) -> String {
    let key = message
        .strip_prefix("stream_options.")
        .and_then(|rest| rest.rsplit_once(" is not supported:"))
        .map(|(key, _)| key)
        .unwrap_or_default();
    if safe_identifier(key) {
        format!("stream_options.{key}: only include_usage is supported")
    } else {
        // The parent is the offender when the nested key itself is unsafe to
        // print. This keeps the response useful without reflecting a path, URL,
        // secret, control character, or arbitrarily long name.
        "stream_options: an unsupported option name is not safe to display".to_string()
    }
}

fn is_static_message(message: &str) -> bool {
    matches!(
        message,
        "logit_bias is not supported: no graph binds a per-token bias input, so a bias could not reach the sampler"
            | "return_token_ids is not supported: token ids are not returned in the response yet"
            | "response_format is not supported: structured output needs the package's grammar masks, which are not staged yet"
            | "ignore_eos = true is not supported: the package's stop ids are honoured by the sampler and the host loop alike"
            | "continue_final_message = true is not supported: the chat template renders whole turns, not a continuation of the last one"
            | "max_tokens and max_completion_tokens disagree; send one"
    )
}

fn is_type_message(req: &Value, message: &str) -> bool {
    let Some((offender, expected)) = message.split_once(" must be ") else {
        return false;
    };
    safe_identifier(offender)
        && req.get(offender).is_some()
        && matches!(
            expected,
            "an integer"
                | "a number"
                | "a boolean"
                | "an object"
                | "a string or an array of strings"
        )
}

fn fallback(req: &Value, message: &str) -> String {
    let offender = message
        .split(|c: char| c.is_whitespace() || matches!(c, ':' | '='))
        .next()
        .unwrap_or_default();
    if safe_identifier(offender) && req.get(offender).is_some() {
        format!("{offender}: invalid request control")
    } else if message.starts_with("stream_options.") && req.get("stream_options").is_some() {
        "stream_options: invalid request control".to_string()
    } else {
        GENERIC.to_string()
    }
}

fn safe_identifier(key: &str) -> bool {
    let mut bytes = key.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
        && key.len() <= 64
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assert_public(message: &str, offender: &str) {
        assert!(
            message.contains(offender),
            "{offender:?} missing from {message:?}"
        );
        for hidden in ["/", "\\", " at 0x", "http://", "https://"] {
            assert!(!message.contains(hidden), "{message:?} exposes {hidden:?}");
        }
        assert!(!message.chars().any(char::is_control), "{message:?}");
    }

    #[test]
    fn exhaustive_rejection_table_names_the_actual_offender() {
        struct Case {
            name: &'static str,
            req: Value,
            legacy: &'static str,
            expected: &'static str,
            offender: &'static str,
        }
        let cases = [
            Case {
                name: "n",
                req: json!({"n": 4}),
                legacy: "n = 4: this server answers one completion per request",
                expected: "n = 4: this server answers one completion per request",
                offender: "n",
            },
            Case {
                name: "logit_bias",
                req: json!({"logit_bias": {"1": 1.0}}),
                legacy: "logit_bias is not supported: no graph binds a per-token bias input, so a bias could not reach the sampler",
                expected: "logit_bias is not supported: no graph binds a per-token bias input, so a bias could not reach the sampler",
                offender: "logit_bias",
            },
            Case {
                name: "return_token_ids",
                req: json!({"return_token_ids": true}),
                legacy: "return_token_ids is not supported: token ids are not returned in the response yet",
                expected: "return_token_ids is not supported: token ids are not returned in the response yet",
                offender: "return_token_ids",
            },
            Case {
                name: "response_format",
                req: json!({"response_format": {"type": "json_object"}}),
                legacy: "response_format is not supported: structured output needs the package's grammar masks, which are not staged yet",
                expected: "response_format is not supported: structured output needs the package's grammar masks, which are not staged yet",
                offender: "response_format",
            },
            Case {
                name: "ignore_eos",
                req: json!({"ignore_eos": true}),
                legacy: "ignore_eos = true is not supported: the package's stop ids are honoured by the sampler and the host loop alike",
                expected: "ignore_eos = true is not supported: the package's stop ids are honoured by the sampler and the host loop alike",
                offender: "ignore_eos",
            },
            Case {
                name: "continue_final_message",
                req: json!({"continue_final_message": true}),
                legacy: "continue_final_message = true is not supported: the chat template renders whole turns, not a continuation of the last one",
                expected: "continue_final_message = true is not supported: the chat template renders whole turns, not a continuation of the last one",
                offender: "continue_final_message",
            },
            Case {
                name: "tools",
                req: json!({"tools": []}),
                legacy: "tools are not implemented yet: internal grammar detail",
                expected: "tools: tool calling is not supported by this build",
                offender: "tools",
            },
            Case {
                name: "tool_choice",
                req: json!({"tool_choice": "auto"}),
                legacy: "tools are not implemented yet: internal grammar detail",
                expected: "tool_choice: tool calling is not supported by this build",
                offender: "tool_choice",
            },
            Case {
                name: "tools and tool_choice",
                req: json!({"tools": [], "tool_choice": "auto"}),
                legacy: "tools are not implemented yet: internal grammar detail",
                expected: "tools, tool_choice: tool calling is not supported by this build",
                offender: "tool_choice",
            },
            Case {
                name: "logprobs",
                req: json!({"logprobs": true}),
                legacy: "logprobs are not served by any package today",
                expected: "logprobs: log probabilities are not supported by this build",
                offender: "logprobs",
            },
            Case {
                name: "top_logprobs",
                req: json!({"top_logprobs": 2}),
                legacy: "logprobs are not served by any package today",
                expected: "top_logprobs: log probabilities are not supported by this build",
                offender: "top_logprobs",
            },
            Case {
                name: "logprobs and top_logprobs",
                req: json!({"logprobs": true, "top_logprobs": 2}),
                legacy: "logprobs are not served by any package today",
                expected: "logprobs, top_logprobs: log probabilities are not supported by this build",
                offender: "top_logprobs",
            },
            Case {
                name: "unknown stream option",
                req: json!({"stream_options": {"foo": 1}}),
                legacy: "stream_options.foo is not supported: only include_usage is read (the usage chunk is sent when it is true)",
                expected: "stream_options.foo: only include_usage is supported",
                offender: "stream_options.foo",
            },
            Case {
                name: "stream_options type",
                req: json!({"stream_options": true}),
                legacy: "stream_options must be an object",
                expected: "stream_options must be an object",
                offender: "stream_options",
            },
            Case {
                name: "budget disagreement",
                req: json!({"max_tokens": 8, "max_completion_tokens": 9}),
                legacy: "max_tokens and max_completion_tokens disagree; send one",
                expected: "max_tokens and max_completion_tokens disagree; send one",
                offender: "max_completion_tokens",
            },
        ];
        assert_eq!(
            cases.len(),
            15,
            "update the rejection table and this test together"
        );
        for case in cases {
            let actual = public_control_messages(&case.req, vec![case.legacy.to_string()]);
            assert_eq!(actual, [case.expected], "case {}", case.name);
            assert_public(&actual[0], case.offender);
        }
    }

    #[test]
    fn exhaustive_type_table_preserves_named_safe_reasons() {
        let cases = [
            ("n", "an integer", json!("4")),
            ("seed", "an integer", json!("7")),
            ("max_tokens", "an integer", json!("8")),
            ("max_completion_tokens", "an integer", json!("8")),
            ("temperature", "a number", json!("0.7")),
            ("top_p", "a number", json!("0.9")),
            ("top_k", "an integer", json!("1")),
            ("frequency_penalty", "a number", json!("0.5")),
            ("presence_penalty", "a number", json!("0.5")),
            ("repetition_penalty", "a number", json!("1.0")),
            ("min_p", "a number", json!("0.1")),
            ("stream", "a boolean", json!("yes")),
            ("thinking", "a boolean", json!("yes")),
            ("ignore_eos", "a boolean", json!(1)),
            ("continue_final_message", "a boolean", json!("false")),
            ("logit_bias", "an object", json!(1)),
            ("stop", "a string or an array of strings", json!(7)),
        ];
        assert_eq!(cases.len(), 17, "keep the request type table exhaustive");
        for (name, expected, value) in cases {
            let req = json!({name: value});
            let legacy = format!("{name} must be {expected}");
            let actual = public_control_messages(&req, vec![legacy.clone()]);
            assert_eq!(actual, [legacy], "type case {name}");
            assert_public(&actual[0], name);
        }
    }

    #[test]
    fn both_budget_names_survive_nonpositive_values() {
        for name in ["max_tokens", "max_completion_tokens"] {
            for value in [0, -1] {
                let req = json!({name: value});
                let legacy = format!(
                    "{name} must be a positive integer (got {value}); the runtime would clamp it"
                );
                let actual = public_control_messages(&req, vec![legacy]);
                assert_eq!(
                    actual,
                    [format!(
                        "{name} must be a positive integer; choose a value greater than zero"
                    )]
                );
                assert_public(&actual[0], name);
            }
        }
    }

    #[test]
    fn unsafe_or_unknown_details_are_never_echoed() {
        let cases = [
            (
                json!({"return_token_ids": true}),
                "return_token_ids is not supported: /home/operator/private-token",
                "return_token_ids: invalid request control",
                "private-token",
            ),
            (
                json!({"return_token_ids": true}),
                "return_token_ids is not supported: https://user:hunter2@example.test",
                "return_token_ids: invalid request control",
                "hunter2",
            ),
            (
                json!({"return_token_ids": true}),
                r"return_token_ids is not supported: C:\private\hunter2",
                "return_token_ids: invalid request control",
                "hunter2",
            ),
            (
                json!({"return_token_ids": true}),
                "return_token_ids is not supported: hunter2",
                "return_token_ids: invalid request control",
                "hunter2",
            ),
            (
                json!({"ignore_eos": true}),
                "ignore_eos failed at 0xdeadbeef",
                "ignore_eos: invalid request control",
                "0xdeadbeef",
            ),
            (
                json!({"stream_options": {"/tmp/hunter2": true}}),
                "stream_options./tmp/hunter2 is not supported: internal detail",
                "stream_options: an unsupported option name is not safe to display",
                "hunter2",
            ),
            (
                json!({"stream_options": {"https://user:hunter2@example.test": true}}),
                "stream_options.https://user:hunter2@example.test is not supported: internal detail",
                "stream_options: an unsupported option name is not safe to display",
                "hunter2",
            ),
            (
                json!({"stream_options": {"a is not supported: b": true}}),
                "stream_options.a is not supported: b is not supported: only include_usage is read",
                "stream_options: an unsupported option name is not safe to display",
                "a is not supported",
            ),
            (json!({}), "cache read /models/hunter2 failed", GENERIC, "hunter2"),
            (json!({}), "", GENERIC, "0x"),
        ];
        for (req, legacy, expected, hidden) in cases {
            let actual = public_control_messages(&req, vec![legacy.to_string()]);
            assert_eq!(actual, [expected], "legacy input {legacy:?}");
            assert!(
                !actual[0].contains(hidden),
                "{:?} exposes {hidden:?}",
                actual[0]
            );
            assert!(!actual[0].contains('/'), "{:?}", actual[0]);
            assert!(!actual[0].contains('\\'), "{:?}", actual[0]);
        }
    }

    #[test]
    fn message_normalization_preserves_order() {
        let req = json!({"return_token_ids": true, "tool_choice": "auto"});
        let errors = vec![
            "return_token_ids is not supported: token ids are not returned in the response yet"
                .to_string(),
            "tools are not implemented yet: internal detail".to_string(),
        ];
        let actual = public_control_messages(&req, errors);
        assert_eq!(
            actual,
            [
                "return_token_ids is not supported: token ids are not returned in the response yet",
                "tool_choice: tool calling is not supported by this build",
            ]
        );
    }
}
