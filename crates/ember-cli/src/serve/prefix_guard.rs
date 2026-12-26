//! Fail-fast prefix-cache admission guard (`X-Ember-Require-Exact-Prefix` /
//! `X-Ember-Min-Cached-Tokens` and matching JSON body controls).
//!
//! Checked immediately after `prefix_admit` and before any GPU prefill or
//! page-pool lease: if the restored KV prefix falls below the caller's
//! required floor, the server abandons the prefix admission cleanly (zero page
//! or snapshot row leaks) and returns `409 Conflict` (`code: "prefix_cache_miss"`)
//! carrying `cached_tokens`, `prompt_tokens`, and `required_tokens`.

use super::{header_value, record_error, ChatInput, Metrics, NetConn};
use crate::protocols::WireProtocol;

/// Top-level JSON field requiring the full cacheable prompt prefix to hit.
pub(crate) const REQUIRE_EXACT_PREFIX_FIELD: &str = "require_exact_prefix";

/// Top-level JSON field setting a minimum cached prompt token floor.
pub(crate) const MIN_CACHED_TOKENS_FIELD: &str = "min_cached_tokens";

/// HTTP request header requiring the full cacheable prompt prefix to hit.
pub(crate) const REQUIRE_EXACT_PREFIX_HEADER: &str = "x-ember-require-exact-prefix";

/// HTTP request header setting a minimum cached prompt token floor.
pub(crate) const MIN_CACHED_TOKENS_HEADER: &str = "x-ember-min-cached-tokens";

/// Per-request fail-fast prefix-cache admission requirement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PrefixRequirement {
    /// Require every cacheable token of the prompt (`prompt_len - 1` under
    /// exact continuation, or all whole KV pages strictly before the last token
    /// under page-aligned caching) to be served from cache.
    pub(crate) require_exact_prefix: bool,
    /// Require at least this many prompt tokens to be served from cache.
    pub(crate) min_cached_tokens: Option<usize>,
}

/// Structured details of a failed fail-fast prefix-cache assertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefixCacheMiss {
    pub(crate) cached_tokens: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) required_tokens: usize,
}

impl PrefixRequirement {
    /// Whether this request asked for any fail-fast prefix-cache guard.
    #[inline]
    pub(crate) const fn is_active(self) -> bool {
        self.require_exact_prefix || self.min_cached_tokens.is_some()
    }

    /// Combine two requirements, keeping the stricter bound on both fields so
    /// an inner JSON body cannot weaken an outer proxy/header guard.
    #[inline]
    pub(crate) fn combine(self, other: Self) -> Self {
        let min_cached_tokens = match (self.min_cached_tokens, other.min_cached_tokens) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Self {
            require_exact_prefix: self.require_exact_prefix || other.require_exact_prefix,
            min_cached_tokens,
        }
    }

    /// Minimum cached tokens required for a prompt of `prompt_len` tokens under
    /// the serving boot's `page_tokens` and `exact_continue` geometry.
    pub(crate) fn required_tokens(
        self,
        prompt_len: usize,
        page_tokens: usize,
        exact_continue: bool,
    ) -> usize {
        let exact_floor = if self.require_exact_prefix {
            let max_prefix = prompt_len.saturating_sub(1);
            if exact_continue {
                max_prefix
            } else {
                let page = page_tokens.max(1);
                (max_prefix / page) * page
            }
        } else {
            0
        };
        exact_floor.max(self.min_cached_tokens.unwrap_or(0))
    }

    /// Check a `prefix_admit` hit length against this requirement. Returns
    /// `Some(PrefixCacheMiss)` when the request must fail fast with `409`.
    pub(crate) fn check(
        self,
        cached_tokens: usize,
        prompt_len: usize,
        page_tokens: usize,
        exact_continue: bool,
    ) -> Option<PrefixCacheMiss> {
        if !self.is_active() {
            return None;
        }
        let required_tokens = self.required_tokens(prompt_len, page_tokens, exact_continue);
        if cached_tokens < required_tokens {
            Some(PrefixCacheMiss {
                cached_tokens,
                prompt_tokens: prompt_len,
                required_tokens,
            })
        } else {
            None
        }
    }
}

/// Parse and validate optional JSON `"require_exact_prefix"` and
/// `"min_cached_tokens"` fields. Absent or `null` values are neutral.
pub(crate) fn parse_prefix_requirement_json(
    req: &serde_json::Value,
) -> Result<PrefixRequirement, String> {
    let require_exact_prefix = match req.get(REQUIRE_EXACT_PREFIX_FIELD).filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("{REQUIRE_EXACT_PREFIX_FIELD} must be a boolean"))?,
    };
    let min_cached_tokens = match req.get(MIN_CACHED_TOKENS_FIELD).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                format!("{MIN_CACHED_TOKENS_FIELD} must be a non-negative integer")
            })?;
            Some(usize::try_from(n).unwrap_or(usize::MAX))
        }
    };
    Ok(PrefixRequirement {
        require_exact_prefix,
        min_cached_tokens,
    })
}

/// Parse optional `X-Ember-Require-Exact-Prefix` and `X-Ember-Min-Cached-Tokens`
/// HTTP request headers (case-insensitive).
pub(crate) fn parse_prefix_requirement_headers(headers: &str) -> Result<PrefixRequirement, String> {
    let require_exact_prefix = match header_value(headers, REQUIRE_EXACT_PREFIX_HEADER)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => false,
        Some(raw) => {
            if raw.eq_ignore_ascii_case("1")
                || raw.eq_ignore_ascii_case("true")
                || raw.eq_ignore_ascii_case("yes")
                || raw.eq_ignore_ascii_case("on")
            {
                true
            } else if raw.eq_ignore_ascii_case("0")
                || raw.eq_ignore_ascii_case("false")
                || raw.eq_ignore_ascii_case("no")
                || raw.eq_ignore_ascii_case("off")
            {
                false
            } else {
                return Err(
                    "X-Ember-Require-Exact-Prefix must be a boolean (1/0, true/false)".into(),
                );
            }
        }
    };
    let min_cached_tokens = match header_value(headers, MIN_CACHED_TOKENS_HEADER)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some(raw) => {
            let n = raw.parse::<u64>().map_err(|_| {
                "X-Ember-Min-Cached-Tokens must be a non-negative integer".to_string()
            })?;
            Some(usize::try_from(n).unwrap_or(usize::MAX))
        }
    };
    Ok(PrefixRequirement {
        require_exact_prefix,
        min_cached_tokens,
    })
}

/// Copy present non-null prefix-requirement JSON fields onto a canonical chat
/// body built from a non-chat protocol route.
pub(crate) fn carry_prefix_requirement(from: &serde_json::Value, to: &mut serde_json::Value) {
    let Some(obj) = to.as_object_mut() else {
        return;
    };
    for key in [REQUIRE_EXACT_PREFIX_FIELD, MIN_CACHED_TOKENS_FIELD] {
        if let Some(value) = from.get(key).filter(|v| !v.is_null()) {
            obj.insert(key.to_string(), value.clone());
        }
    }
}

/// Combine header-level prefix-cache guards onto a prepared [`ChatInput`].
pub(crate) fn apply_header_prefix_requirement(
    input: &mut ChatInput,
    headers: &str,
) -> Result<(), String> {
    let header_req = parse_prefix_requirement_headers(headers)?;
    input.prefix_requirement = input.prefix_requirement.combine(header_req);
    Ok(())
}

/// Answer a failed fail-fast prefix-cache assertion with `409 Conflict` and
/// structured hit/prompt/required token counts in the route's error envelope.
pub(crate) fn reply_prefix_cache_miss(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    miss: PrefixCacheMiss,
) {
    metrics
        .prefix_guard_rejects
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    record_error(conn, metrics);
    let message = format!(
        "prefix cache miss: cached {} of {} prompt tokens (required >= {})",
        miss.cached_tokens, miss.prompt_tokens, miss.required_tokens
    );
    let body = match protocol {
        WireProtocol::Messages => serde_json::json!({
            "type": "error",
            "error": {
                "type": "prefix_cache_miss",
                "message": message,
                "cached_tokens": miss.cached_tokens,
                "prompt_tokens": miss.prompt_tokens,
                "required_tokens": miss.required_tokens,
            }
        }),
        WireProtocol::Ollama => serde_json::json!({
            "error": message,
            "code": "prefix_cache_miss",
            "cached_tokens": miss.cached_tokens,
            "prompt_tokens": miss.prompt_tokens,
            "required_tokens": miss.required_tokens,
        }),
        WireProtocol::Chat | WireProtocol::Responses | WireProtocol::Completions => {
            serde_json::json!({
                "error": {
                    "message": message,
                    "type": "prefix_cache_miss",
                    "code": "prefix_cache_miss",
                    "cached_tokens": miss.cached_tokens,
                    "prompt_tokens": miss.prompt_tokens,
                    "required_tokens": miss.required_tokens,
                }
            })
        }
    };
    conn.write_error("409 Conflict", &body.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_and_header_prefix_requirements_and_combines_strictest() {
        assert_eq!(
            parse_prefix_requirement_json(&serde_json::json!({})).unwrap(),
            PrefixRequirement::default()
        );
        assert_eq!(
            parse_prefix_requirement_json(&serde_json::json!({
                "require_exact_prefix": null,
                "min_cached_tokens": null
            }))
            .unwrap(),
            PrefixRequirement::default()
        );
        let body = parse_prefix_requirement_json(&serde_json::json!({
            "require_exact_prefix": false,
            "min_cached_tokens": 1024
        }))
        .unwrap();
        assert_eq!(
            body,
            PrefixRequirement {
                require_exact_prefix: false,
                min_cached_tokens: Some(1024),
            }
        );
        assert!(parse_prefix_requirement_json(&serde_json::json!({
            "require_exact_prefix": "yes"
        }))
        .is_err());
        assert!(parse_prefix_requirement_json(&serde_json::json!({
            "min_cached_tokens": -1
        }))
        .is_err());
        assert!(parse_prefix_requirement_json(&serde_json::json!({
            "min_cached_tokens": "1024"
        }))
        .is_err());

        let hdr = parse_prefix_requirement_headers(
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Require-Exact-Prefix: 1\r\nX-Ember-Min-Cached-Tokens: 2048\r\n\r\n",
        )
        .unwrap();
        assert_eq!(
            hdr,
            PrefixRequirement {
                require_exact_prefix: true,
                min_cached_tokens: Some(2048),
            }
        );
        let combined = body.combine(hdr);
        assert_eq!(
            combined,
            PrefixRequirement {
                require_exact_prefix: true,
                min_cached_tokens: Some(2048),
            }
        );
        // Inner JSON cannot weaken an outer header floor.
        let weakened = hdr.combine(PrefixRequirement {
            require_exact_prefix: false,
            min_cached_tokens: Some(128),
        });
        assert_eq!(weakened, hdr);

        assert!(parse_prefix_requirement_headers(
            "POST / HTTP/1.1\r\nX-Ember-Require-Exact-Prefix: maybe\r\n\r\n"
        )
        .is_err());
        assert!(parse_prefix_requirement_headers(
            "POST / HTTP/1.1\r\nX-Ember-Min-Cached-Tokens: nope\r\n\r\n"
        )
        .is_err());
    }

    #[test]
    fn required_tokens_respects_page_alignment_and_exact_continue() {
        let exact = PrefixRequirement {
            require_exact_prefix: true,
            min_cached_tokens: None,
        };
        // Page-aligned (page_tokens = 64): prompt 200 -> max cacheable is floor(199/64)*64 = 192.
        assert_eq!(exact.required_tokens(200, 64, false), 192);
        // Exact-continue: prompt 200 -> max cacheable is 199 (at least 1 token prefilled).
        assert_eq!(exact.required_tokens(200, 64, true), 199);
        // Exact boundary 128 -> max_prefix = 127 -> page-aligned floor is 64, exact is 127.
        assert_eq!(exact.required_tokens(128, 64, false), 64);
        assert_eq!(exact.required_tokens(128, 64, true), 127);

        // Hit passes; shortfall returns structured PrefixCacheMiss.
        assert_eq!(exact.check(192, 200, 64, false), None);
        assert_eq!(
            exact.check(128, 200, 64, false),
            Some(PrefixCacheMiss {
                cached_tokens: 128,
                prompt_tokens: 200,
                required_tokens: 192,
            })
        );

        let floor = PrefixRequirement {
            require_exact_prefix: false,
            min_cached_tokens: Some(12_000),
        };
        assert_eq!(floor.check(12_000, 12_500, 64, false), None);
        assert_eq!(
            floor.check(4_096, 12_500, 64, false),
            Some(PrefixCacheMiss {
                cached_tokens: 4_096,
                prompt_tokens: 12_500,
                required_tokens: 12_000,
            })
        );
    }

    #[test]
    fn admission_prefix_guard_fails_fast_with_409_zero_leak_and_admits_on_hit() {
        use std::io::Read as _;
        use std::sync::Arc;

        use crate::prefix_cache::StateArm;
        use crate::serve::admit::{PreparedBatchAdmission, PreparedBatchJoin};
        use crate::serve::tests::{
            declare_restore_graph, pair, pooled_hit_serving, store_pooled_entry,
        };
        use crate::serve::{BatchLane, ChatInput, LaneReply, RequestStamp, TestControls};

        let page_tokens = 16usize;
        let mut serving = pooled_hit_serving(page_tokens, 8);
        declare_restore_graph(&mut serving);

        let prompt: Vec<u32> = (100..100 + 80).collect(); // 5 pages -> max page-aligned prefix = 64
        let make_prepared = |ids: Vec<u32>, req: PrefixRequirement| {
            let (conn, client) = pair();
            let input = ChatInput {
                ids: Arc::new(ids),
                budget: 8,
                eos: ember_core::mtp::EosPolicy::default(),
                token_stops: Vec::new(),
                sampling: ember_core::stage::Sampling::default(),
                logprobs: None,
                grammar: None,
                packed_grammar: None,
                tool: false,
                native: None,
                reasoning_expected: false,
                session_boundary: 0,
                own_session_boundary: 0,
                replay_anchor: 0,
                structural_shared_boundary: 0,
                exact_end_ok: false,
                shared_head: false,
                images: Vec::new(),
                audio: None,
                media: crate::modality::MediaSpans::default(),
                streaming: false,
                include_usage: false,
                include_timings: false,
                continuous_usage_stats: false,
                test: TestControls::default(),
                cache_salt: None,
                prefix_requirement: req,
                n: 1,
            };
            (
                PreparedBatchJoin {
                    conn,
                    lane: BatchLane {
                        input,
                        session: None,
                        req: Arc::new(serde_json::json!({})),
                        reply: LaneReply::Chat,
                        stamp: RequestStamp { fixed: None },
                        precomputed_local_chain: None,
                        precomputed_dm_chain: None,
                    },
                    internal_self_test_lane: false,
                    enqueued_at: None,
                },
                client,
            )
        };

        // 1. Cold cache + require_exact_prefix -> 409 Conflict with zero pool/snapshot leak.
        let before_in_use = serving.kv_pool.as_ref().unwrap().in_use();
        let before_reserved = serving.reserved_snapshots.len();
        let (prepared, mut client) = make_prepared(
            prompt.clone(),
            PrefixRequirement {
                require_exact_prefix: true,
                min_cached_tokens: None,
            },
        );
        let outcome = serving
            .admit_prepared_dp_ep_join(Box::new(prepared), 0, &mut [], true, false)
            .expect("cold guarded admission");
        assert!(matches!(outcome, PreparedBatchAdmission::Refused));
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 409 Conflict\r\n"), "got: {raw}");
        let body: serde_json::Value =
            serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["error"]["code"], "prefix_cache_miss");
        assert_eq!(body["error"]["cached_tokens"], 0);
        assert_eq!(body["error"]["prompt_tokens"], 80);
        assert_eq!(body["error"]["required_tokens"], 64);
        assert_eq!(serving.kv_pool.as_ref().unwrap().in_use(), before_in_use);
        assert_eq!(serving.reserved_snapshots.len(), before_reserved);
        assert_eq!(
            serving
                .metrics
                .prefix_guard_rejects
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "one fail-fast 409 increments ember_prefix_guard_rejects_total"
        );

        // 2. Store 64-token prefix (4 pages), then assert:
        //    - min_cached_tokens: 72 -> still 409 Conflict (cached=64 < required=72) AND releases reader pin!
        //    - require_exact_prefix: true -> hits 64 == 64 and ADMITS cleanly!
        let _stored_lease = store_pooled_entry(
            &mut serving,
            prompt[..64].to_vec(),
            1,
            64,
            8,
            StateArm::Dense,
        );
        let after_store_in_use = serving.kv_pool.as_ref().unwrap().in_use();

        let (prepared_short, mut client_short) = make_prepared(
            prompt.clone(),
            PrefixRequirement {
                require_exact_prefix: false,
                min_cached_tokens: Some(72),
            },
        );
        let outcome_short = serving
            .admit_prepared_dp_ep_join(Box::new(prepared_short), 0, &mut [], true, false)
            .expect("shortfall guarded admission");
        assert!(matches!(outcome_short, PreparedBatchAdmission::Refused));
        let mut raw_short = String::new();
        client_short.read_to_string(&mut raw_short).unwrap();
        assert!(
            raw_short.starts_with("HTTP/1.1 409 Conflict\r\n"),
            "got: {raw_short}"
        );
        let body_short: serde_json::Value =
            serde_json::from_str(raw_short.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body_short["error"]["cached_tokens"], 64);
        assert_eq!(body_short["error"]["required_tokens"], 72);
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().in_use(),
            after_store_in_use
        );
        assert_eq!(serving.reserved_snapshots.len(), 0);
        assert!(
            serving
                .cached
                .iter()
                .all(|e| !e.in_use && e.shared_readers == 0),
            "409 refusal must release the pinned cached prefix reader"
        );
        assert_eq!(
            serving
                .metrics
                .prefix_guard_rejects
                .load(std::sync::atomic::Ordering::Relaxed),
            2,
            "the min-cached-tokens 409 increments the counter again"
        );

        let (prepared_hit, _client_hit) = make_prepared(
            prompt,
            PrefixRequirement {
                require_exact_prefix: true,
                min_cached_tokens: Some(64),
            },
        );
        let outcome_hit = serving
            .admit_prepared_dp_ep_join(Box::new(prepared_hit), 0, &mut [], true, false)
            .expect("exact-prefix hit admission");
        match outcome_hit {
            PreparedBatchAdmission::Lane(lane) => {
                assert_eq!(lane.resume.prefix_len, 64);
            }
            _ => panic!("expected Lane on exact prefix hit"),
        }
    }
}
