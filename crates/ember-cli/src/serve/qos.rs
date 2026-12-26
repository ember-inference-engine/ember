//! Single-box interactive QoS request priority (`Interactive`, `Normal`,
//! `Background`) for zero-jitter mixed prefill+decode scheduling.
//!
//! Clients select priority via either:
//! - HTTP header `X-Ember-Priority: interactive | normal | background` (also
//!   accepts `priority`/`high` -> `Interactive`, `default`/`auto` -> `Normal`,
//!   `flex`/`low`/`batch` -> `Background`; takes precedence over body fields so
//!   operators/proxies can enforce QoS).
//! - JSON body `"priority": "interactive" | "normal" | "background"` (or soft
//!   fallback on standard OpenAI `"service_tier": "priority" | "flex"` without
//!   breaking existing `service_tier` compatibility tests).
//!
//! When omitted, every request resolves to [`RequestPriority::Normal`], leaving
//! all existing admission, prefill, and decode scheduling behavior bit-for-bit
//! unchanged.

use std::sync::{Arc, OnceLock};

use serde_json::Value;

use crate::dp_ep_schedule::{
    DP_EP_QOS_BACKGROUND_ONLY_PREFILL, DP_EP_QOS_INTERACTIVE_DECODE, DP_EP_QOS_INTERACTIVE_PREFILL,
};

use super::dp_ep_wave::next_prefill_report;
use super::Live;

/// Top-level JSON field naming a request's scheduling priority tier.
pub(crate) const PRIORITY_FIELD: &str = "priority";

/// HTTP request header naming a request's scheduling priority tier.
pub(crate) const PRIORITY_HEADER: &str = "x-ember-priority";

/// Per-request scheduling priority tier ordered `Background < Normal < Interactive`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(crate) enum RequestPriority {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

impl RequestPriority {
    #[inline]
    pub(crate) const fn as_canonical_str(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::Normal => "normal",
            Self::Interactive => "interactive",
        }
    }
}

/// Parse an explicit `"priority"` / `X-Ember-Priority` string token.
pub(crate) fn parse_priority_str(raw: &str) -> Result<RequestPriority, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(RequestPriority::Normal);
    }
    if trimmed.eq_ignore_ascii_case("interactive")
        || trimmed.eq_ignore_ascii_case("high")
        || trimmed.eq_ignore_ascii_case("priority")
    {
        Ok(RequestPriority::Interactive)
    } else if trimmed.eq_ignore_ascii_case("normal")
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        Ok(RequestPriority::Normal)
    } else if trimmed.eq_ignore_ascii_case("background")
        || trimmed.eq_ignore_ascii_case("low")
        || trimmed.eq_ignore_ascii_case("flex")
        || trimmed.eq_ignore_ascii_case("batch")
    {
        Ok(RequestPriority::Background)
    } else {
        Err(format!(
            "{PRIORITY_FIELD} must be one of interactive, normal, or background"
        ))
    }
}

/// Validate and parse the optional JSON `"priority"` field (strict on invalid
/// values), falling back softly to OpenAI `"service_tier"` (`"priority"` /
/// `"flex"`) when `"priority"` is absent.
pub(crate) fn parse_priority_json(req: &Value) -> Result<Option<RequestPriority>, String> {
    if let Some(value) = req.get(PRIORITY_FIELD).filter(|v| !v.is_null()) {
        let Some(raw) = value.as_str() else {
            return Err(format!("{PRIORITY_FIELD} must be a string"));
        };
        return parse_priority_str(raw).map(Some);
    }
    if let Some(tier) = req.get("service_tier").and_then(Value::as_str) {
        let trimmed = tier.trim();
        if trimmed.eq_ignore_ascii_case("priority") {
            return Ok(Some(RequestPriority::Interactive));
        }
        if trimmed.eq_ignore_ascii_case("flex") {
            return Ok(Some(RequestPriority::Background));
        }
    }
    Ok(None)
}

/// Return the trimmed value of the **last** `X-Ember-Priority` HTTP header line
/// when present, matching `world_proxy::dp_ep::request_priority_tier` and
/// reverse-proxy header-append override semantics.
fn last_priority_header(headers: &str) -> Option<&str> {
    headers.lines().rev().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(PRIORITY_HEADER)
            .then(|| value.trim())
    })
}

/// Extract the effective `X-Ember-Priority` HTTP header when present.
///
/// Matches `world_proxy::dp_ep::request_priority_tier`:
/// - Absent header returns `None` (caller falls back to JSON body fields).
/// - When one or more `X-Ember-Priority` headers are present, the **last**
///   header wins (so proxy/operator appends override client headers), and blank
///   or unrecognized tokens fail closed to `Some(RequestPriority::Normal)`
///   rather than falling back to untrusted JSON body fields.
pub(crate) fn parse_priority_header(headers: &str) -> Option<RequestPriority> {
    let raw = last_priority_header(headers)?;
    Some(parse_priority_str(raw).unwrap_or(RequestPriority::Normal))
}

/// Resolve the effective priority stored in a validated request JSON object.
#[inline]
pub(crate) fn priority_from_req(req: &Value) -> RequestPriority {
    parse_priority_json(req)
        .ok()
        .flatten()
        .unwrap_or(RequestPriority::Normal)
}

/// Zero-allocation check whether an unparsed HTTP request (`headers` + raw JSON
/// `body`) carries `RequestPriority::Interactive` — used by `DeferredDpEpJoin`
/// before full JSON parsing finishes.
///
/// Header precedence is fail-closed and last-header-wins (matching
/// `world_proxy::dp_ep::request_priority_tier`): if any `X-Ember-Priority`
/// header is present, only an explicit `Interactive` last header token returns
/// `true` (blank, unrecognized, or non-interactive headers never fall back to
/// the JSON body).
pub(crate) fn raw_request_is_interactive(headers: &str, body: &[u8]) -> bool {
    if let Some(priority) = parse_priority_header(headers) {
        return priority == RequestPriority::Interactive;
    }
    scan_top_level_body_priority(body) == RequestPriority::Interactive
}

/// Lightweight zero-allocation top-level JSON object scanner extracting
/// `"priority"` (and soft fallback `"service_tier"`). Handles nested objects,
/// arrays, and string escapes so keys inside `"messages"` or tool payloads
/// never spoof top-level request priority.
fn scan_top_level_body_priority(body: &[u8]) -> RequestPriority {
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
    }
    fn read_simple_string<'a>(b: &'a [u8], i: &mut usize) -> Option<Option<&'a str>> {
        if *i >= b.len() || b[*i] != b'"' {
            return None;
        }
        *i += 1;
        let start = *i;
        let mut escaped = false;
        while *i < b.len() {
            let rel = memchr::memchr2(b'"', b'\\', &b[*i..])?;
            *i += rel;
            if b[*i] == b'\\' {
                escaped = true;
                *i = (*i).saturating_add(2);
            } else {
                let end = *i;
                *i += 1;
                if escaped {
                    return Some(None);
                }
                return Some(std::str::from_utf8(&b[start..end]).ok());
            }
        }
        None
    }
    fn skip_value(b: &[u8], i: &mut usize) -> bool {
        skip_ws(b, i);
        if *i >= b.len() {
            return false;
        }
        match b[*i] {
            b'"' => read_simple_string(b, i).is_some(),
            b'{' | b'[' => {
                let mut depth = 0usize;
                while *i < b.len() {
                    match b[*i] {
                        b'"' => {
                            if read_simple_string(b, i).is_none() {
                                return false;
                            }
                        }
                        b'{' | b'[' => {
                            depth += 1;
                            *i += 1;
                        }
                        b'}' | b']' => {
                            depth -= 1;
                            *i += 1;
                            if depth == 0 {
                                return true;
                            }
                        }
                        _ => *i += 1,
                    }
                }
                false
            }
            _ => {
                while *i < b.len()
                    && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    *i += 1;
                }
                true
            }
        }
    }

    static PRIORITY_FINDER: OnceLock<memchr::memmem::Finder<'static>> = OnceLock::new();
    static SERVICE_TIER_FINDER: OnceLock<memchr::memmem::Finder<'static>> = OnceLock::new();
    let priority_finder =
        PRIORITY_FINDER.get_or_init(|| memchr::memmem::Finder::new(b"\"priority\""));
    let tier_finder =
        SERVICE_TIER_FINDER.get_or_init(|| memchr::memmem::Finder::new(b"\"service_tier\""));
    if priority_finder.find(body).is_none() && tier_finder.find(body).is_none() {
        return RequestPriority::Normal;
    }

    let mut i = 0usize;
    skip_ws(body, &mut i);
    if i >= body.len() || body[i] != b'{' {
        return RequestPriority::Normal;
    }
    i += 1;
    let mut explicit_priority: Option<RequestPriority> = None;
    let mut service_tier_priority: Option<RequestPriority> = None;
    loop {
        skip_ws(body, &mut i);
        if i >= body.len() || body[i] == b'}' {
            break;
        }
        let Some(key_opt) = read_simple_string(body, &mut i) else {
            break;
        };
        skip_ws(body, &mut i);
        if i >= body.len() || body[i] != b':' {
            break;
        }
        i += 1;
        skip_ws(body, &mut i);
        match key_opt {
            Some("priority") => {
                if i < body.len() && body[i] == b'"' {
                    if let Some(val_opt) = read_simple_string(body, &mut i) {
                        explicit_priority = val_opt.and_then(|s| parse_priority_str(s).ok());
                    } else {
                        break;
                    }
                } else if skip_value(body, &mut i) {
                    explicit_priority = None;
                } else {
                    break;
                }
            }
            Some("service_tier") => {
                if i < body.len() && body[i] == b'"' {
                    if let Some(val_opt) = read_simple_string(body, &mut i) {
                        service_tier_priority = val_opt.and_then(|raw| {
                            let trimmed = raw.trim();
                            if trimmed.eq_ignore_ascii_case("priority") {
                                Some(RequestPriority::Interactive)
                            } else if trimmed.eq_ignore_ascii_case("flex") {
                                Some(RequestPriority::Background)
                            } else {
                                None
                            }
                        });
                    } else {
                        break;
                    }
                } else if skip_value(body, &mut i) {
                    service_tier_priority = None;
                } else {
                    break;
                }
            }
            _ => {
                if !skip_value(body, &mut i) {
                    break;
                }
            }
        }
        skip_ws(body, &mut i);
        if i < body.len() && body[i] == b',' {
            i += 1;
        } else {
            break;
        }
    }
    explicit_priority
        .or(service_tier_priority)
        .unwrap_or(RequestPriority::Normal)
}

/// Copy an explicit `"priority"` (or soft `"service_tier"`) field from a client
/// body into a canonical chat body so every protocol shares one spelling.
pub(crate) fn carry_priority(from: &Value, to: &mut Value) {
    let Some(obj) = to.as_object_mut() else {
        return;
    };
    if let Some(value) = from.get(PRIORITY_FIELD).filter(|v| !v.is_null()) {
        obj.insert(PRIORITY_FIELD.to_string(), value.clone());
    } else if let Some(tier) = from.get("service_tier").and_then(Value::as_str) {
        let trimmed = tier.trim();
        if trimmed.eq_ignore_ascii_case("priority") || trimmed.eq_ignore_ascii_case("flex") {
            obj.entry("service_tier".to_string())
                .or_insert_with(|| Value::String(tier.to_string()));
        }
    }
}

/// Stamp an outer `X-Ember-Priority` HTTP header onto a mutable JSON request
/// body (header wins over body when present).
pub(crate) fn apply_header_priority_to_req(req: &mut Value, headers: &str) {
    let Some(priority) = parse_priority_header(headers) else {
        return;
    };
    if let Some(obj) = req.as_object_mut() {
        obj.insert(
            PRIORITY_FIELD.to_string(),
            Value::String(priority.as_canonical_str().to_string()),
        );
    }
}

/// Stamp an outer `X-Ember-Priority` HTTP header onto a shared `Arc<Value>`
/// request body, cloning ONLY when the header is present and changes the stored
/// canonical `"priority"` value.
pub(crate) fn apply_header_priority_to_shared_req(req: &mut Arc<Value>, headers: &str) {
    let Some(priority) = parse_priority_header(headers) else {
        return;
    };
    let canonical = priority.as_canonical_str();
    if req.get(PRIORITY_FIELD).and_then(Value::as_str) == Some(canonical) {
        return;
    }
    if let Some(obj) = Arc::make_mut(req).as_object_mut() {
        obj.insert(
            PRIORITY_FIELD.to_string(),
            Value::String(canonical.to_string()),
        );
    }
}

/// Compute this rank's compact 1-byte [`crate::rank_group::DpEpRankStepReport::qos_flags`]
/// bitmask across all live non-finished lanes in a single O(`lives.len()`) scan.
pub(crate) fn rank_qos_flags(lives: &[Live]) -> u8 {
    let mut flags = 0u8;
    let mut any_prefill = false;
    let mut any_non_bg_prefill = false;
    for lane in lives {
        if lane.done {
            continue;
        }
        let prio = lane.request_priority();
        if next_prefill_report(lane).is_some() {
            any_prefill = true;
            if prio == RequestPriority::Interactive {
                flags |= DP_EP_QOS_INTERACTIVE_PREFILL;
                any_non_bg_prefill = true;
            } else if prio != RequestPriority::Background {
                any_non_bg_prefill = true;
            }
        } else if prio == RequestPriority::Interactive {
            flags |= DP_EP_QOS_INTERACTIVE_DECODE;
        }
    }
    if any_prefill && !any_non_bg_prefill {
        flags |= DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn priority_parsing_and_header_override_work_across_aliases() {
        assert_eq!(parse_priority_json(&json!({})).unwrap(), None);
        assert_eq!(
            parse_priority_json(&json!({"priority": null})).unwrap(),
            None
        );
        assert_eq!(
            parse_priority_json(&json!({"priority": "interactive"})).unwrap(),
            Some(RequestPriority::Interactive)
        );
        assert_eq!(
            parse_priority_json(&json!({"priority": "HIGH"})).unwrap(),
            Some(RequestPriority::Interactive)
        );
        assert_eq!(
            parse_priority_json(&json!({"priority": "normal"})).unwrap(),
            Some(RequestPriority::Normal)
        );
        assert_eq!(
            parse_priority_json(&json!({"priority": "background"})).unwrap(),
            Some(RequestPriority::Background)
        );
        assert_eq!(
            parse_priority_json(&json!({"priority": "flex"})).unwrap(),
            Some(RequestPriority::Background)
        );
        assert!(parse_priority_json(&json!({"priority": "ultra"})).is_err());
        assert!(parse_priority_json(&json!({"priority": 42})).is_err());

        // Soft fallback to standard OpenAI service_tier without breaking unknown tiers.
        assert_eq!(
            parse_priority_json(&json!({"service_tier": "priority"})).unwrap(),
            Some(RequestPriority::Interactive)
        );
        assert_eq!(
            parse_priority_json(&json!({"service_tier": "flex"})).unwrap(),
            Some(RequestPriority::Background)
        );
        assert_eq!(
            parse_priority_json(&json!({"service_tier": "auto"})).unwrap(),
            None
        );
        assert_eq!(
            parse_priority_json(&json!({"service_tier": "custom-ignored"})).unwrap(),
            None
        );

        // Header overrides body when present.
        let mut req = Arc::new(json!({"priority": "background"}));
        apply_header_priority_to_shared_req(
            &mut req,
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: interactive\r\n",
        );
        assert_eq!(priority_from_req(&req), RequestPriority::Interactive);

        // Absent header leaves Arc untouched.
        let mut untouched = Arc::new(json!({"model": "dsv41"}));
        let ptr_before = Arc::as_ptr(&untouched);
        apply_header_priority_to_shared_req(
            &mut untouched,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n",
        );
        assert_eq!(Arc::as_ptr(&untouched), ptr_before);
        assert_eq!(priority_from_req(&untouched), RequestPriority::Normal);
    }

    #[test]
    fn priority_ordering_is_strictly_background_lt_normal_lt_interactive() {
        assert!(RequestPriority::Background < RequestPriority::Normal);
        assert!(RequestPriority::Normal < RequestPriority::Interactive);
    }

    #[test]
    fn raw_request_is_interactive_scans_top_level_body_and_honors_header_precedence() {
        let no_hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
        assert!(raw_request_is_interactive(
            no_hdr,
            br#"{"model":"dsv41","messages":[{"role":"user","content":"hi"}],"priority":"interactive"}"#,
        ));
        assert!(raw_request_is_interactive(
            no_hdr,
            br#"{"service_tier":"priority","messages":[{"role":"user","content":"hi"}]}"#,
        ));
        // Explicit `"priority": "background"` overrides `"service_tier": "priority"`.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"service_tier":"priority","priority":"background"}"#,
        ));
        // Nested `"priority": "interactive"` inside messages/metadata must NOT spoof top-level priority.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"messages":[{"role":"user","content":"\"priority\":\"interactive\"","meta":{"priority":"interactive"}}]}"#,
        ));
        // Explicit header wins fail-closed over JSON body (both downgrade and invalid).
        let bg_hdr = "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: background\r\n";
        assert!(!raw_request_is_interactive(
            bg_hdr,
            br#"{"priority":"interactive"}"#,
        ));
        let invalid_hdr = "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: bogus\r\n";
        assert!(!raw_request_is_interactive(
            invalid_hdr,
            br#"{"priority":"interactive"}"#,
        ));
        let inter_hdr = "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: interactive\r\n";
        assert!(raw_request_is_interactive(
            inter_hdr,
            br#"{"priority":"background"}"#,
        ));
    }

    #[test]
    fn duplicate_invalid_and_blank_headers_fail_closed_and_last_header_wins() {
        // Reverse-proxy append semantics: last X-Ember-Priority header wins across
        // parse_priority_header, raw_request_is_interactive, and apply_header_priority_to_*.
        let proxy_downgrade = "POST /v1/chat/completions HTTP/1.1\r\n\
            X-Ember-Priority: interactive\r\n\
            X-Ember-Priority: background\r\n";
        assert_eq!(
            parse_priority_header(proxy_downgrade),
            Some(RequestPriority::Background)
        );
        assert!(!raw_request_is_interactive(
            proxy_downgrade,
            br#"{"priority":"interactive"}"#,
        ));

        let mut req_val = json!({"priority": "interactive"});
        apply_header_priority_to_req(&mut req_val, proxy_downgrade);
        assert_eq!(priority_from_req(&req_val), RequestPriority::Background);

        let mut shared = Arc::new(json!({"priority": "interactive"}));
        apply_header_priority_to_shared_req(&mut shared, proxy_downgrade);
        assert_eq!(priority_from_req(&shared), RequestPriority::Background);

        // Reverse direction: proxy upgrade overrides client background header.
        let proxy_upgrade = "POST /v1/chat/completions HTTP/1.1\r\n\
            X-Ember-Priority: background\r\n\
            X-Ember-Priority: interactive\r\n";
        assert_eq!(
            parse_priority_header(proxy_upgrade),
            Some(RequestPriority::Interactive)
        );
        assert!(raw_request_is_interactive(
            proxy_upgrade,
            br#"{"priority":"background"}"#,
        ));

        // Unrecognized and blank X-Ember-Priority headers must fail closed to Normal
        // and overwrite BOTH body `"priority"` and soft `"service_tier": "priority"`.
        for fail_closed_hdr in [
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: bogus\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority:    \r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: interactive\r\nX-Ember-Priority: bogus\r\n",
        ] {
            assert_eq!(
                parse_priority_header(fail_closed_hdr),
                Some(RequestPriority::Normal),
                "header={fail_closed_hdr:?}"
            );
            assert!(!raw_request_is_interactive(
                fail_closed_hdr,
                br#"{"priority":"interactive"}"#,
            ));
            assert!(!raw_request_is_interactive(
                fail_closed_hdr,
                br#"{"service_tier":"priority"}"#,
            ));

            for body in [
                json!({"priority": "interactive"}),
                json!({"service_tier": "priority"}),
            ] {
                let mut val = body.clone();
                apply_header_priority_to_req(&mut val, fail_closed_hdr);
                assert_eq!(priority_from_req(&val), RequestPriority::Normal);

                let mut arc = Arc::new(body);
                apply_header_priority_to_shared_req(&mut arc, fail_closed_hdr);
                assert_eq!(priority_from_req(&arc), RequestPriority::Normal);
            }
        }

        // Zero-clone fast path when header matches already-canonical `"priority"`.
        let mut already_canonical = Arc::new(json!({"priority": "interactive"}));
        let ptr_before = Arc::as_ptr(&already_canonical);
        apply_header_priority_to_shared_req(
            &mut already_canonical,
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Priority: interactive\r\n",
        );
        assert_eq!(Arc::as_ptr(&already_canonical), ptr_before);
    }

    #[test]
    fn raw_body_priority_scan_handles_duplicate_keys_null_and_blank_priority() {
        let no_hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
        // Later `"priority": null` clears earlier `"priority": "interactive"`.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"priority":"interactive","priority":null}"#,
        ));
        // Later `"service_tier": "auto"` clears earlier `"service_tier": "priority"`.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"service_tier":"priority","service_tier":"auto"}"#,
        ));
        // Later `"service_tier": null` clears earlier `"service_tier": "priority"`.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"service_tier":"priority","service_tier":null}"#,
        ));
        // Explicit blank `"priority": ""` resolves to Normal and overrides `"service_tier": "priority"`.
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"service_tier":"priority","priority":""}"#,
        ));
        // Escaped quotes inside a large preceding string and truncated trailing
        // backslashes are handled safely by the memchr2 scanner.
        let mut big = br#"{"messages":[{"role":"user","content":""#.to_vec();
        for _ in 0..512 {
            big.extend_from_slice(br#"escaped \"priority\":\"background\" text "#);
        }
        big.extend_from_slice(br#""}],"priority":"interactive"}"#);
        assert!(raw_request_is_interactive(no_hdr, &big));
        assert!(!raw_request_is_interactive(
            no_hdr,
            br#"{"messages":"unterminated \"priority\"\"#,
        ));
    }
}
