//! Live host-cache byte telemetry for `/metrics`.
//!
//! Two bounded host-side request caches grow beside the two-tier KV pool:
//! the shared [`PromptTokenCache`] (rendered prompts, ids and interned render
//! keys) and [`RawChatPrefixCache`] (raw message prefixes, tools, control
//! shells and Responses/Messages protocol caches). Their ceilings are the
//! dominant non-VMM host allocations under 1M-context agent sessions, so the
//! front's live `/metrics` append path reports live bytes and limits beside
//! the `ember_vmm_tier_*` gauges without entering the dispatch loop.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use super::raw_body_cache::{RawChatPrefixCache, RawPrefixCacheBytes};
use crate::prompt_token_cache::{PromptTokenCache, PromptTokenCacheBytes};

/// Per-snapshot host-cache handles attached once at boot for the front's
/// scrape path (stored on `MetricsSnapshot`, never in a process-wide static).
#[derive(Clone)]
pub(crate) struct HostCacheMetricsHandles {
    prompt_tokens: Arc<Mutex<PromptTokenCache>>,
    raw_body_cache: Arc<RawChatPrefixCache>,
}

impl std::fmt::Debug for HostCacheMetricsHandles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostCacheMetricsHandles")
            .finish_non_exhaustive()
    }
}

impl HostCacheMetricsHandles {
    pub(crate) fn new(
        prompt_tokens: Arc<Mutex<PromptTokenCache>>,
        raw_body_cache: Arc<RawChatPrefixCache>,
    ) -> Self {
        Self {
            prompt_tokens,
            raw_body_cache,
        }
    }

    /// Take one cheap snapshot for a `/metrics` scrape.
    pub(crate) fn snapshot(&self) -> HostCacheMetricsSnapshot {
        let prompt = self
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .live_bytes();
        let raw = self.raw_body_cache.live_bytes();
        HostCacheMetricsSnapshot { prompt, raw }
    }
}

/// One scrape's live host-cache byte gauges.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostCacheMetricsSnapshot {
    pub(crate) prompt: PromptTokenCacheBytes,
    pub(crate) raw: RawPrefixCacheBytes,
}

/// Append live `ember_*_cache_bytes` Prometheus gauges onto `out`.
pub(in crate::serve) fn append_host_cache_metrics_text(
    out: &mut String,
    snap: HostCacheMetricsSnapshot,
) {
    let _ = write!(
        out,
        "\n# HELP ember_prompt_token_cache_bytes Live host bytes in the shared PromptTokenCache (ids, renders, interned keys).\n\
         # TYPE ember_prompt_token_cache_bytes gauge\n\
         ember_prompt_token_cache_bytes {}\n\
         # HELP ember_prompt_token_cache_limit_bytes Configured byte ceiling of the shared PromptTokenCache.\n\
         # TYPE ember_prompt_token_cache_limit_bytes gauge\n\
         ember_prompt_token_cache_limit_bytes {}\n\
         # HELP ember_raw_prefix_cache_bytes Live host bytes in RawChatPrefixCache (raw messages, tools, control shells, protocol caches).\n\
         # TYPE ember_raw_prefix_cache_bytes gauge\n\
         ember_raw_prefix_cache_bytes {}\n\
         # HELP ember_raw_prefix_cache_limit_bytes Sum of the configured RawChatPrefixCache byte budgets.\n\
         # TYPE ember_raw_prefix_cache_limit_bytes gauge\n\
         ember_raw_prefix_cache_limit_bytes {}\n",
        snap.prompt.total_bytes,
        snap.prompt.limit_bytes,
        snap.raw.total_bytes,
        snap.raw.limit_bytes,
    );
}

/// Append live host-cache byte gauge fields onto a JSON object buffer (before
/// the closing `}`).
pub(in crate::serve) fn append_host_cache_metrics_json_fields(
    out: &mut String,
    has_existing: bool,
    snap: HostCacheMetricsSnapshot,
) {
    let prefix = if has_existing { "," } else { "" };
    let _ = write!(
        out,
        "{prefix}\"ember_prompt_token_cache_bytes\":{},\
         \"ember_prompt_token_cache_limit_bytes\":{},\
         \"ember_raw_prefix_cache_bytes\":{},\
         \"ember_raw_prefix_cache_limit_bytes\":{}",
        snap.prompt.total_bytes,
        snap.prompt.limit_bytes,
        snap.raw.total_bytes,
        snap.raw.limit_bytes,
    );
}

/// Insert live host-cache byte gauge fields into a parsed JSON metrics object.
pub(in crate::serve) fn insert_host_cache_metrics_json(
    value: &mut serde_json::Value,
    snap: HostCacheMetricsSnapshot,
) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    map.insert(
        "ember_prompt_token_cache_bytes".to_owned(),
        snap.prompt.total_bytes.into(),
    );
    map.insert(
        "ember_prompt_token_cache_limit_bytes".to_owned(),
        snap.prompt.limit_bytes.into(),
    );
    map.insert(
        "ember_raw_prefix_cache_bytes".to_owned(),
        snap.raw.total_bytes.into(),
    );
    map.insert(
        "ember_raw_prefix_cache_limit_bytes".to_owned(),
        snap.raw.limit_bytes.into(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_handles_report_zero_live_bytes_and_nonzero_limits() {
        let handles = HostCacheMetricsHandles::new(
            Arc::new(Mutex::new(PromptTokenCache::new())),
            Arc::new(RawChatPrefixCache::new()),
        );
        let snap = handles.snapshot();
        assert_eq!(snap.prompt.total_bytes, 0);
        assert!(snap.prompt.limit_bytes > 0);
        assert_eq!(snap.raw.total_bytes, 0);
        assert!(snap.raw.limit_bytes > 0);
    }

    #[test]
    fn text_json_append_and_insert_preserve_values_and_base_bodies() {
        let snap = HostCacheMetricsSnapshot {
            prompt: PromptTokenCacheBytes {
                total_bytes: 33,
                limit_bytes: 3_221_225_472,
            },
            raw: RawPrefixCacheBytes {
                total_bytes: 101,
                limit_bytes: 3_221_225_472,
            },
        };

        let mut text = String::from("ember_connection_keep_alive_total 1\n");
        append_host_cache_metrics_text(&mut text, snap);
        assert!(text.contains("ember_prompt_token_cache_bytes 33\n"));
        assert!(text.contains("ember_prompt_token_cache_limit_bytes 3221225472\n"));
        assert!(text.contains("ember_raw_prefix_cache_bytes 101\n"));
        assert!(text.contains("ember_raw_prefix_cache_limit_bytes 3221225472\n"));

        let mut json = String::from("{");
        append_host_cache_metrics_json_fields(&mut json, false, snap);
        json.push('}');
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["ember_prompt_token_cache_bytes"], 33);
        assert_eq!(value["ember_raw_prefix_cache_bytes"], 101);
        assert_eq!(
            value["ember_prompt_token_cache_limit_bytes"],
            3_221_225_472u64
        );

        let mut object = serde_json::json!({"existing": 7});
        insert_host_cache_metrics_json(&mut object, snap);
        assert_eq!(object["existing"], 7);
        assert_eq!(object["ember_prompt_token_cache_bytes"], 33);
        assert_eq!(
            object["ember_raw_prefix_cache_limit_bytes"],
            3_221_225_472u64
        );
    }
}
