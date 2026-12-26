//! Named Pinned Brain Anchors and HTTP/1.1 Transactional Continuations
//! (`/v1/continuations` and `"continuation_id"` delta turns).
//!
//! Provides a bounded, credential-scoped, content-addressed store of immutable
//! conversation/repo prefixes (Git-for-KV-Continuations) so coding agents and
//! orchestrators can:
//! 1. Pin canonical shared prefixes (e.g. a 40k-token repository snapshot) via
//!    `POST /v1/continuations` with `"pinned": true`, protecting matching
//!    `CachedPrefix` entries in VRAM and Host-VMM from LRU eviction and
//!    `CACHE_PROTECTED_WINDOW_MS` expiry until explicitly unpinned or TTL-expired.
//! 2. Fork/append immutable CoW branches via `POST /v1/continuations/{id}/append`,
//!    `POST /v1/continuations/{id}/fork` (atomic N-way CoW batch fork),
//!    or `parent_id` without resending the shared prefix over HTTP.
//! 3. Send compact delta turns on `POST /v1/chat/completions` carrying
//!    `"continuation_id": "<id-or-name>"` and only the new delta `messages`:
//!    Ember expands the canonical prefix + tools + cache_salt in memory before
//!    tokenization so `PromptTokenCache` and KV prefix cache hit identically.
//!
//! Every continuation ID is a deterministic content address over
//! `(scope, parent_id, messages, tools, cache_salt, name)` (never a rank-local
//! counter or wall clock), matching `FileStore` (`serve/files.rs`) so
//! multi-rank DP-EP / TP worlds return byte-identical responses on every rank.

pub(crate) mod dispatch;
pub(crate) mod fork;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    chat_input, parse_cache_salt_header, parse_cache_salt_json, prefix_render, Serving,
    CACHE_SALT_FIELD, MAX_REQUEST_BODY_BYTES,
};
use crate::prefix_cache::CacheSalt;
use crate::protocols::ProtocolError;
use crate::session_cache::{BlockChain, BlockDigest};

/// Top-level JSON field naming a stored continuation (ID or alias) on chat turns.
pub(crate) const CONTINUATION_ID_FIELD: &str = "continuation_id";

/// Maximum stored continuations per rank.
pub(crate) const MAX_CONTINUATIONS: usize = 16_384;

/// Total serialized byte budget across all stored continuations per rank
/// (measured over deduplicated Arc-shared message chunks and tool menus).
pub(crate) const MAX_CONTINUATION_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum messages in an expanded continuation + delta request.
pub(crate) const MAX_EXPANDED_MESSAGES: usize = 4096;

/// Maximum serialized byte budget for one expanded continuation + delta request.
pub(crate) const MAX_EXPANDED_BYTES: usize = MAX_REQUEST_BODY_BYTES;

/// Cryptographic pin key matching `CachedPrefix::chain` (`(domain, tip_hash)`).
pub(crate) type AnchorPinKey = ([u8; 32], BlockDigest);

/// Precomputed token count and cryptographic KV-cache pin keys for a stored
/// continuation.
#[derive(Clone, Debug, Default)]
pub(crate) struct PinBasis {
    pub(crate) token_count: usize,
    pub(crate) pin_keys: Vec<AnchorPinKey>,
}

/// Bounded, thread-safe continuation and pinned-anchor store owned by `Serving`
/// and shared with `BatchPrepEnv` via `Arc`.
#[derive(Debug, Default)]
pub(crate) struct ContinuationStore {
    inner: Mutex<StoreInner>,
    /// Only the clock is shared across ranks, never the rank-local pin keys.
    world_clock: Option<Arc<crate::rank_group::continuation_clock::WorldContinuationClock>>,
    /// Fast lock-free indicator: when `false`, eviction paths skip locking and
    /// return `None` in one relaxed atomic load.
    has_pins: AtomicBool,
    /// Total pinned records currently stored in `inner.records` (including any
    /// whose TTL elapsed on the local clock since the last mutating call).
    /// Lets read-only `/metrics` and `/health` scrapes skip locking when zero.
    stored_pinned: AtomicU64,
    /// Active pinned continuations, updated whenever the record set is rebuilt
    /// or sampled read-only at a scrape timestamp (#2658 gauge).
    anchors_active: Arc<AtomicU64>,
    /// Prompt tokens avoided by committed `/v1/continuations` delta expansions
    /// (#2658 counter).
    delta_tokens_saved: Arc<AtomicU64>,
    /// Live continuation records currently stored in `inner.records` (gauge).
    stored_records: Arc<AtomicU64>,
    /// Live deduplicated CoW bytes currently charged in `inner.bytes` (gauge).
    stored_bytes_gauge: Arc<AtomicU64>,
    /// Unpinned continuation records evicted by CRUD-ordered LRU (counter).
    evictions: Arc<AtomicU64>,
    /// Continuation creates/appends refused with HTTP 400 due to pinned
    /// capacity or byte-budget exhaustion (counter).
    budget_rejects: Arc<AtomicU64>,
}

/// Precomputed incremental DP-EP prefix-routing metadata for a stored
/// continuation so `world_proxy` can route delta turns on the full expanded
/// message history without re-scanning parent messages.
#[derive(Clone, Debug)]
pub(crate) struct ContinuationRouting {
    pub(crate) routing_id: u64,
    pub(crate) cursor: crate::world_proxy::json_scan::MessagePrefixCursor,
    pub(crate) body_salt: Option<CacheSalt>,
    pub(crate) token_count: usize,
}

/// Persistent copy-on-write message chunk shared via `Arc` across append
/// chains so appending a delta never clones or double-charges parent messages.
#[derive(Debug)]
pub(super) struct MessageNode {
    chunk_id: u64,
    parent: Option<Arc<MessageNode>>,
    delta: Arc<[Value]>,
    total_len: usize,
    delta_bytes: usize,
    total_bytes: usize,
}

impl MessageNode {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.total_len
    }

    fn collect_chunks(&self) -> Vec<&MessageNode> {
        let mut chunks = Vec::new();
        let mut cur = Some(self);
        while let Some(node) = cur {
            chunks.push(node);
            cur = node.parent.as_deref();
        }
        chunks.reverse();
        chunks
    }

    pub(super) fn flatten_into(&self, out: &mut Vec<Value>) {
        for chunk in self.collect_chunks() {
            out.extend(chunk.delta.iter().cloned());
        }
    }
}

impl Drop for MessageNode {
    fn drop(&mut self) {
        // Drop ancestors iteratively so long CoW append chains cannot overflow
        // the call stack.
        let mut current = self.parent.take();
        while let Some(node) = current {
            if let Ok(mut owned) = Arc::try_unwrap(node) {
                current = owned.parent.take();
            } else {
                break;
            }
        }
    }
}

/// Arc-shared tool menu with a deterministic CRUD allocation id for exact
/// deduplicated byte accounting across parent/child continuation chains.
#[derive(Debug)]
struct SharedTools {
    tools_id: u64,
    values: Arc<[Value]>,
    bytes: usize,
}

#[derive(Debug)]
struct StoreInner {
    records: BTreeMap<String, ContinuationRecord>,
    /// `scope -> (alias_name -> continuation_id)` for zero-allocation alias lookups.
    names: HashMap<String, HashMap<String, String>>,
    /// Deduplicated live message-chunk refcounts: `chunk_id -> (refcount, bytes)`.
    chunk_refs: HashMap<u64, (usize, usize), crate::serve::SlotBuildHasher>,
    /// Deduplicated live tool-menu refcounts: `tools_id -> (refcount, bytes)`.
    tools_refs: HashMap<u64, (usize, usize), crate::serve::SlotBuildHasher>,
    bytes: usize,
    max_continuations: usize,
    max_bytes: usize,
    /// Monotonic CRUD sequence incremented strictly on replicated CRUD
    /// operations so unpinned LRU eviction is bit-identical across all ranks.
    crud_seq: u64,
    /// Monotonic CRUD allocation counter for `MessageNode::chunk_id` and
    /// `SharedTools::tools_id`.
    next_alloc_id: u64,
    pinned_anchors: Arc<HashSet<AnchorPinKey>>,
    /// Earliest expiry across all records, including unpinned parents.
    next_expiry_ms: Option<u64>,
    /// The immutable inventory is valid throughout this half-open interval.
    /// Unlike CRUD expiry, passing a pin deadline never removes a record.
    pins_from_ms: u64,
    pins_until_ms: Option<u64>,
}

impl Default for StoreInner {
    fn default() -> Self {
        Self::with_limits(MAX_CONTINUATIONS, MAX_CONTINUATION_BYTES)
    }
}

impl StoreInner {
    fn with_limits(max_continuations: usize, max_bytes: usize) -> Self {
        Self {
            records: BTreeMap::new(),
            names: HashMap::new(),
            chunk_refs: HashMap::default(),
            tools_refs: HashMap::default(),
            bytes: 0,
            max_continuations: max_continuations.max(1),
            max_bytes: max_bytes.max(1),
            crud_seq: 0,
            next_alloc_id: 0,
            pinned_anchors: Arc::new(HashSet::new()),
            next_expiry_ms: None,
            pins_from_ms: 0,
            pins_until_ms: None,
        }
    }

    #[inline]
    fn next_crud_seq(&mut self) -> u64 {
        self.crud_seq = self.crud_seq.saturating_add(1);
        self.crud_seq
    }

    #[inline]
    fn next_alloc_id(&mut self) -> u64 {
        self.next_alloc_id = self.next_alloc_id.saturating_add(1);
        self.next_alloc_id
    }
}

#[derive(Clone, Debug)]
struct ContinuationRecord {
    id: String,
    name: Option<String>,
    parent_id: Option<String>,
    scope: String,
    messages: Arc<MessageNode>,
    tools: Option<Arc<SharedTools>>,
    cache_salt_raw: Option<String>,
    pinned: bool,
    pin_keys: Vec<AnchorPinKey>,
    token_count: usize,
    ttl_secs: Option<u64>,
    expires_at_ms: Option<u64>,
    last_crud_seq: u64,
    routing: Arc<ContinuationRouting>,
}

impl ContinuationRecord {
    fn is_expired(&self, now_ms: u64) -> bool {
        self.expires_at_ms.is_some_and(|exp| now_ms >= exp)
    }

    /// Deterministic JSON representation (never carries a rank-local clock).
    fn metadata_json(&self) -> Value {
        json!({
            "object": "continuation",
            "id": self.id,
            "name": self.name,
            "parent_id": self.parent_id,
            "message_count": self.messages.len(),
            "token_count": self.token_count,
            "has_tools": self.tools.is_some(),
            "pinned": self.pinned,
            "ttl_secs": self.ttl_secs,
        })
    }
}

fn continuation_id(
    scope: &str,
    parent_id: Option<&str>,
    name: Option<&str>,
    messages: &[Value],
    tools: Option<&[Value]>,
    cache_salt_raw: Option<&str>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ember.continuation.v1\0");
    hasher.update(scope.as_bytes());
    hasher.update([0]);
    if let Some(parent) = parent_id {
        hasher.update(parent.as_bytes());
    }
    hasher.update([0]);
    if let Some(alias) = name {
        hasher.update(alias.as_bytes());
    }
    hasher.update([0]);
    if let Some(salt) = cache_salt_raw {
        hasher.update(salt.as_bytes());
    }
    hasher.update([0]);
    let msgs_bytes = serde_json::to_vec(messages).unwrap_or_default();
    hasher.update((msgs_bytes.len() as u64).to_le_bytes());
    hasher.update(&msgs_bytes);
    if let Some(tools) = tools {
        let tools_bytes = serde_json::to_vec(tools).unwrap_or_default();
        hasher.update((tools_bytes.len() as u64).to_le_bytes());
        hasher.update(&tools_bytes);
    }
    format!("cont-{}", &hex::encode(hasher.finalize())[..32])
}

/// Query-stripped routes serialized by the world front and serviced between
/// continuous DP-EP steps. The HTTP handler owns method and scope checks.
pub(crate) fn is_continuation_crud_route(route: &str) -> bool {
    route == "/v1/continuations" || route.starts_with("/v1/continuations/")
}

fn valid_alias_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.contains('/')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':' | b'@'))
}

struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_approx_bytes(values: &[Value]) -> usize {
    let mut counter = CountingWriter(0);
    if serde_json::to_writer(&mut counter, values).is_ok() {
        counter.0
    } else {
        0
    }
}

fn pin_keys_from_tokens(
    serving: &Serving,
    tokens: &[u32],
    cache_salt: Option<CacheSalt>,
) -> Vec<AnchorPinKey> {
    let page_tokens = serving.page_tokens.max(1);
    let Some(boot) = serving.prefix_boot.as_ref() else {
        return Vec::new();
    };
    if tokens.len() < page_tokens {
        return Vec::new();
    }
    let mut keys = Vec::with_capacity(2);
    for reasoning in [false, true] {
        let render = prefix_render(reasoning, &serving.render);
        let domain = boot
            .key_with_salt(Vec::new(), render, cache_salt)
            .domain_digest();
        let chain = BlockChain::new(page_tokens, domain, tokens);
        if let Some(&tip) = chain.hashes().last() {
            let key = (chain.domain(), tip);
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// Compute tokenized length and cryptographic `BlockChain` pin keys for a
/// continuation without running any GPU work.
pub(super) fn unsupported_schema_protocol_error(
    refusal: &ember_core::grammar_schema::SchemaRefusal,
) -> ProtocolError {
    let grammar_err = crate::grammar_serve::GrammarRefusal::unsupported_schema(refusal);
    ProtocolError {
        status: 400,
        message: grammar_err.message().to_string(),
        code: Some(grammar_err.code()),
    }
}

pub(crate) fn compute_pin_basis(
    serving: &Serving,
    messages: &[Value],
    tools: Option<&[Value]>,
    cache_salt: Option<CacheSalt>,
    pin: bool,
    explicit_pin_tokens: Option<&[u32]>,
) -> PinBasis {
    if let Some(tokens) = explicit_pin_tokens {
        let pin_keys = if pin {
            pin_keys_from_tokens(serving, tokens, cache_salt)
        } else {
            Vec::new()
        };
        return PinBasis {
            token_count: tokens.len(),
            pin_keys,
        };
    }
    let mut probe = serde_json::Map::new();
    probe.insert("messages".into(), Value::Array(messages.to_vec()));
    probe.insert("max_tokens".into(), json!(1));
    if let Some(tools) = tools {
        probe.insert("tools".into(), Value::Array(tools.to_vec()));
    }
    let probe_val = Value::Object(probe);
    if let Ok(input) = chat_input(
        serving,
        &serving.tokenizer,
        &probe_val,
        "/v1/chat/completions",
    ) {
        let pin_keys = if pin {
            pin_keys_from_tokens(serving, &input.ids, cache_salt)
        } else {
            Vec::new()
        };
        return PinBasis {
            token_count: input.ids.len(),
            pin_keys,
        };
    }
    // Fallback when a system-only prefix cannot be rendered standalone by a
    // chat template: measure approximate token count cleanly without failing.
    let mut approx_tokens = 0usize;
    for msg in messages {
        if let Some(content) = msg.get("content").and_then(Value::as_str) {
            if let Ok(ids) = serving.tokenizer.encode(content) {
                approx_tokens = approx_tokens.saturating_add(ids.len());
            }
        }
    }
    PinBasis {
        token_count: approx_tokens,
        pin_keys: Vec::new(),
    }
}

impl ContinuationStore {
    pub(super) fn new(
        world_clock: Option<Arc<crate::rank_group::continuation_clock::WorldContinuationClock>>,
    ) -> Self {
        Self {
            world_clock,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn with_limits(
        world_clock: Option<Arc<crate::rank_group::continuation_clock::WorldContinuationClock>>,
        max_continuations: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            inner: Mutex::new(StoreInner::with_limits(max_continuations, max_bytes)),
            world_clock,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn stored_bytes(&self) -> usize {
        self.lock().bytes
    }

    #[cfg(test)]
    pub(crate) fn stored_count(&self) -> usize {
        self.lock().records.len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn publish_anchors(&self, inner: &StoreInner) {
        let active = inner.records.values().filter(|rec| rec.pinned).count() as u64;
        self.stored_pinned.store(active, Ordering::Relaxed);
        self.anchors_active.store(active, Ordering::Relaxed);
        self.stored_records
            .store(inner.records.len() as u64, Ordering::Relaxed);
        self.stored_bytes_gauge
            .store(inner.bytes as u64, Ordering::Relaxed);
    }

    /// Shared gauge handle for `/metrics` snapshots.
    pub(crate) fn anchors_active_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.anchors_active)
    }

    /// Shared counter handle for `/metrics` snapshots.
    pub(crate) fn delta_tokens_saved_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.delta_tokens_saved)
    }

    /// Shared live stored-record count gauge handle for `/metrics` snapshots.
    pub(crate) fn stored_count_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.stored_records)
    }

    /// Shared live deduplicated CoW byte gauge handle for `/metrics` snapshots.
    pub(crate) fn stored_bytes_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.stored_bytes_gauge)
    }

    /// Shared unpinned LRU eviction counter handle for `/metrics` snapshots.
    pub(crate) fn evictions_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.evictions)
    }

    /// Shared fail-closed budget-rejection counter handle for `/metrics` snapshots.
    pub(crate) fn budget_rejects_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.budget_rejects)
    }

    /// Active pinned continuations as of the last record mutation or scrape.
    #[cfg(test)]
    pub(crate) fn anchors_active(&self) -> u64 {
        self.anchors_active.load(Ordering::Relaxed)
    }

    /// Prompt tokens saved by admitted delta expansions since boot.
    pub(crate) fn delta_tokens_saved(&self) -> u64 {
        self.delta_tokens_saved.load(Ordering::Relaxed)
    }

    /// Record prompt tokens saved by a continuation delta expansion that was
    /// actually admitted (not discarded after speculative pre-prep or refused).
    pub(crate) fn record_delta_tokens_saved(&self, tokens: u64) {
        if tokens > 0 {
            self.delta_tokens_saved.fetch_add(tokens, Ordering::Relaxed);
        }
    }

    /// Count unexpired pinned continuations at `now_ms` without mutating or
    /// purging stored records, and refresh the `anchors_active` gauge.
    ///
    /// Read-only `/metrics` and `/health` scrapes must filter TTL rather than
    /// destructively deleting records whose TTL elapsed on the local clock
    /// ahead of a delayed stamped request from another rank (#37394). No lock
    /// is taken when no pinned record is stored.
    pub(crate) fn anchors_active_at(&self, now_ms: u64) -> u64 {
        if self.stored_pinned.load(Ordering::Relaxed) == 0 {
            self.anchors_active.store(0, Ordering::Relaxed);
            return 0;
        }
        let now_ms = self
            .world_clock
            .as_ref()
            .map_or(now_ms, |clock| clock.now_ms());
        let inner = self.lock();
        let active = inner
            .records
            .values()
            .filter(|rec| rec.pinned && !rec.is_expired(now_ms))
            .count() as u64;
        self.anchors_active.store(active, Ordering::Relaxed);
        active
    }

    /// Snapshot the active set of pinned `(domain, tip_hash)` KV anchor keys.
    ///
    /// When no continuations are pinned (the default), takes one relaxed atomic
    /// load and returns `None` without touching the mutex. Does not purge
    /// records from `inner.records` so background KV eviction on one rank can
    /// never race ahead of an in-flight world-stamped HTTP request across a
    /// TTL boundary. Only ordered CRUD purges on its stamped clock.
    pub(crate) fn snapshot_pinned_anchors(
        &self,
        now_ms: u64,
    ) -> Option<Arc<HashSet<AnchorPinKey>>> {
        if !self.has_pins.load(Ordering::Relaxed) {
            return None;
        }
        // Centralize the epoch choice here: capacity/branch reclamation also
        // receives a cache-local LRU timestamp, not an HTTP continuation stamp.
        let now_ms = self
            .world_clock
            .as_ref()
            .map_or(now_ms, |clock| clock.now_ms());
        let mut inner = self.lock();
        if now_ms < inner.pins_from_ms || inner.pins_until_ms.is_some_and(|end| now_ms >= end) {
            inner.refresh_pins(now_ms);
            // Keep the live pinned-anchor gauge aligned across non-destructive
            // TTL boundary transitions without purging stored records.
            let active = inner
                .records
                .values()
                .filter(|rec| rec.pinned && !rec.is_expired(now_ms))
                .count() as u64;
            self.anchors_active.store(active, Ordering::Relaxed);
        }
        (!inner.pinned_anchors.is_empty()).then(|| Arc::clone(&inner.pinned_anchors))
    }

    /// Create a continuation (`POST /v1/continuations`) or append to a parent
    /// (`POST /v1/continuations/{parent}/append`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn create_or_append<F>(
        &self,
        body: &Value,
        forced_parent: Option<&str>,
        scope: &str,
        headers: &str,
        now_ms: u64,
        compute_basis: F,
    ) -> Result<Value, ProtocolError>
    where
        F: FnOnce(&[Value], Option<&[Value]>, Option<CacheSalt>, bool, Option<&[u32]>) -> PinBasis,
    {
        self.create_or_append_with_raw(
            body,
            None,
            forced_parent,
            scope,
            headers,
            now_ms,
            compute_basis,
        )
    }

    /// Create or append a continuation while optionally using the raw HTTP JSON
    /// body to accumulate exact wire-order [`MessagePrefixCursor`] fingerprints
    /// for DP-EP routing parity with unstripped `/v1/chat/completions` turns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_or_append_with_raw<F>(
        &self,
        body: &Value,
        raw_body: Option<&[u8]>,
        forced_parent: Option<&str>,
        scope: &str,
        headers: &str,
        now_ms: u64,
        compute_basis: F,
    ) -> Result<Value, ProtocolError>
    where
        F: FnOnce(&[Value], Option<&[Value]>, Option<CacheSalt>, bool, Option<&[u32]>) -> PinBasis,
    {
        let Some(obj) = body.as_object() else {
            return Err(ProtocolError::bad_request(
                "continuation body must be a JSON object",
            ));
        };
        let parent_ref: Option<&str> = match forced_parent {
            Some(p) => Some(p),
            None => match obj.get("parent_id").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => {
                    let s = v.as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
                        ProtocolError::bad_request("parent_id must be a non-empty string")
                    })?;
                    Some(s)
                }
            },
        };
        let name: Option<String> = match obj.get("name").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ProtocolError::bad_request("name must be a string"))?;
                if !valid_alias_name(s) {
                    return Err(ProtocolError::bad_request(
                        "name must be 1..=128 ASCII characters from [A-Za-z0-9_.:@-]",
                    ));
                }
                Some(s.to_string())
            }
        };
        let pinned = match obj.get("pinned").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| ProtocolError::bad_request("pinned must be a boolean"))?,
        };
        let ttl_secs = match obj.get("ttl_secs").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v.as_u64().filter(|&n| n > 0).ok_or_else(|| {
                    ProtocolError::bad_request("ttl_secs must be a positive integer")
                })?;
                Some(n)
            }
        };
        let body_salt_raw: Option<String> = match obj.get(CACHE_SALT_FIELD).filter(|v| !v.is_null())
        {
            None => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| ProtocolError::bad_request("cache_salt must be a string"))?;
                (!s.is_empty()).then(|| s.to_string())
            }
        };
        let _ = parse_cache_salt_json(body).map_err(ProtocolError::bad_request)?;
        let delta_messages: Vec<Value> = match obj.get("messages").filter(|v| !v.is_null()) {
            None => {
                if parent_ref.is_none() {
                    return Err(ProtocolError::bad_request(
                        "messages must be a non-empty array when parent_id is absent",
                    ));
                }
                Vec::new()
            }
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ProtocolError::bad_request("messages must be an array"))?;
                if arr.is_empty() && parent_ref.is_none() {
                    return Err(ProtocolError::bad_request(
                        "messages must be a non-empty array when parent_id is absent",
                    ));
                }
                if !arr.iter().all(Value::is_object) {
                    return Err(ProtocolError::bad_request(
                        "each entry in messages must be an object",
                    ));
                }
                arr.clone()
            }
        };
        let explicit_tools: Option<Vec<Value>> = match obj.get("tools").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ProtocolError::bad_request("tools must be an array"))?;
                Some(arr.clone())
            }
        };
        if explicit_tools.is_some() {
            if let Some(raw) = raw_body {
                ember_core::grammar_schema::validate_raw_request_schema_bounds(body, raw)
                    .map_err(|refusal| unsupported_schema_protocol_error(&refusal))?;
            }
        }
        let explicit_pin_tokens: Option<Vec<u32>> =
            match obj.get("pin_token_ids").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| {
                        ProtocolError::bad_request("pin_token_ids must be an array of integers")
                    })?;
                    fork::validate_explicit_pin_token_count(arr.len(), "")?;
                    let mut ids = Vec::with_capacity(arr.len());
                    for item in arr {
                        let id = item
                            .as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or_else(|| {
                                ProtocolError::bad_request(
                                    "pin_token_ids must contain unsigned 32-bit integers",
                                )
                            })?;
                        ids.push(id);
                    }
                    Some(ids)
                }
            };

        // Resolve optional parent outside the tokenization step (only brief lock).
        let (resolved_parent_id, parent_node, parent_tools, merged_salt_raw, parent_cursor) = {
            let mut inner = self.lock();
            if inner.purge_expired(now_ms) {
                inner.rebuild_pinned_anchors();
                self.has_pins
                    .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                self.publish_anchors(&inner);
            }
            if let Some(parent_key) = parent_ref {
                let parent = inner
                    .resolve_scoped(parent_key, scope, now_ms)
                    .ok_or_else(|| {
                        ProtocolError::not_found(format!("continuation {parent_key:?} not found"))
                    })?;
                if parent.messages.len().saturating_add(delta_messages.len())
                    > MAX_EXPANDED_MESSAGES
                {
                    return Err(ProtocolError::bad_request(format!(
                        "continuation exceeds maximum of {MAX_EXPANDED_MESSAGES} messages"
                    )));
                }
                let salt_raw = body_salt_raw.or_else(|| parent.cache_salt_raw.clone());
                (
                    Some(parent.id.clone()),
                    Some(Arc::clone(&parent.messages)),
                    parent.tools.clone(),
                    salt_raw,
                    Some(parent.routing.cursor.clone()),
                )
            } else {
                if delta_messages.len() > MAX_EXPANDED_MESSAGES {
                    return Err(ProtocolError::bad_request(format!(
                        "continuation exceeds maximum of {MAX_EXPANDED_MESSAGES} messages"
                    )));
                }
                (None, None, None, body_salt_raw, None)
            }
        };

        let delta_bytes = json_approx_bytes(&delta_messages);
        let explicit_tools_bytes = explicit_tools.as_deref().map(json_approx_bytes);
        let total_msg_len = parent_node
            .as_ref()
            .map_or(0, |p| p.len())
            .saturating_add(delta_messages.len());
        let total_msg_bytes = parent_node
            .as_ref()
            .map_or(0, |p| p.total_bytes)
            .saturating_add(delta_bytes);
        let tools_bytes = explicit_tools_bytes
            .or_else(|| parent_tools.as_ref().map(|t| t.bytes))
            .unwrap_or(0);
        let pin_tokens_bytes = explicit_pin_tokens.as_deref().map_or(0, |ids| {
            ids.len().saturating_mul(std::mem::size_of::<u32>())
        });
        let expanded_approx_bytes = total_msg_bytes
            .saturating_add(tools_bytes)
            .saturating_add(pin_tokens_bytes);
        if expanded_approx_bytes > MAX_EXPANDED_BYTES {
            return Err(ProtocolError::bad_request(format!(
                "continuation size ({expanded_approx_bytes} bytes) exceeds {MAX_EXPANDED_BYTES}-byte limit"
            )));
        }

        // Borrow root delta (or single-chunk parent on empty-delta append)
        // directly instead of deep-cloning up to 32 MiB of `Value` trees into a
        // transient buffer before hashing and basis measurement.
        let mut merged_owned = Vec::new();
        let merged_messages: &[Value] = match parent_node.as_deref() {
            None => &delta_messages,
            Some(parent) if delta_messages.is_empty() && parent.parent.is_none() => &parent.delta,
            Some(parent) => {
                merged_owned.reserve_exact(total_msg_len);
                parent.flatten_into(&mut merged_owned);
                merged_owned.extend(delta_messages.iter().cloned());
                &merged_owned
            }
        };
        let tools_slice: Option<&[Value]> = explicit_tools
            .as_deref()
            .or_else(|| parent_tools.as_deref().map(|t| t.values.as_ref()));

        let header_salt = parse_cache_salt_header(headers);
        let body_salt = merged_salt_raw.as_deref().and_then(CacheSalt::from_raw);
        let effective_salt = CacheSalt::combine(header_salt, body_salt);

        let basis = compute_basis(
            merged_messages,
            tools_slice,
            effective_salt,
            pinned,
            explicit_pin_tokens.as_deref(),
        );

        let id = continuation_id(
            scope,
            resolved_parent_id.as_deref(),
            name.as_deref(),
            merged_messages,
            tools_slice,
            merged_salt_raw.as_deref(),
        );
        drop(merged_owned);

        let cursor = raw_body
            .and_then(|raw| {
                crate::world_proxy::json_scan::extend_continuation_cursor(
                    parent_cursor.as_ref(),
                    raw,
                )
            })
            .or_else(|| {
                let fallback = json!({ "messages": &delta_messages });
                serde_json::to_vec(&fallback).ok().and_then(|buf| {
                    crate::world_proxy::json_scan::extend_continuation_cursor(
                        parent_cursor.as_ref(),
                        &buf,
                    )
                })
            })
            .unwrap_or_else(|| parent_cursor.unwrap_or_default());
        let expires_at_ms = ttl_secs.map(|s| now_ms.saturating_add(s.saturating_mul(1_000)));
        let meta = json!({
            "object": "continuation",
            "id": id,
            "name": name,
            "parent_id": resolved_parent_id,
            "message_count": total_msg_len,
            "token_count": basis.token_count,
            "has_tools": explicit_tools.is_some() || parent_tools.is_some(),
            "pinned": pinned,
            "ttl_secs": ttl_secs,
        });

        let mut inner = self.lock();
        let purged = inner.purge_expired(now_ms);
        if let Some(pid) = resolved_parent_id.as_deref() {
            let parent_still_valid = inner
                .records
                .get(pid)
                .is_some_and(|r| r.scope == scope && !r.is_expired(now_ms));
            if !parent_still_valid {
                if purged {
                    inner.rebuild_pinned_anchors();
                    self.has_pins
                        .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                    self.publish_anchors(&inner);
                }
                return Err(ProtocolError::not_found(format!(
                    "continuation {:?} not found",
                    parent_ref.unwrap_or(pid)
                )));
            }
        }
        // Idempotent refresh of an existing content-addressed record reuses its
        // stored Arc chunks in place with zero extra byte or slot pressure.
        if inner.records.contains_key(&id) {
            if let Some(pid) = resolved_parent_id.as_deref() {
                if inner.records.contains_key(pid) {
                    let seq = inner.next_crud_seq();
                    if let Some(parent) = inner.records.get_mut(pid) {
                        parent.last_crud_seq = seq;
                    }
                }
            }
            let seq = inner.next_crud_seq();
            let routing_id = inner.next_alloc_id();
            let routing = Arc::new(ContinuationRouting {
                routing_id,
                cursor,
                body_salt,
                token_count: basis.token_count,
            });
            if let Some(existing) = inner.records.get_mut(&id) {
                existing.pinned = pinned;
                existing.pin_keys = basis.pin_keys;
                existing.token_count = basis.token_count;
                existing.ttl_secs = ttl_secs;
                existing.expires_at_ms = expires_at_ms;
                existing.last_crud_seq = seq;
                existing.routing = routing;
            }
            if let Some(alias) = name {
                inner.insert_alias(scope, alias, id);
            }
            inner.rebuild_pinned_anchors();
            self.has_pins
                .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
            self.publish_anchors(&inner);
            return Ok(meta);
        }

        let chunk_id = inner.next_alloc_id();
        let routing = Arc::new(ContinuationRouting {
            routing_id: chunk_id,
            cursor,
            body_salt,
            token_count: basis.token_count,
        });
        let messages = Arc::new(MessageNode {
            chunk_id,
            parent: parent_node,
            delta: Arc::from(delta_messages),
            total_len: total_msg_len,
            delta_bytes,
            total_bytes: total_msg_bytes,
        });
        let tools = match explicit_tools {
            Some(t) => {
                let tools_id = inner.next_alloc_id();
                Some(Arc::new(SharedTools {
                    tools_id,
                    values: Arc::from(t),
                    bytes: explicit_tools_bytes.unwrap_or(0),
                }))
            }
            None => parent_tools,
        };

        let mut seen_chunks = HashSet::with_hasher(crate::serve::SlotBuildHasher::default());
        let needed_bytes =
            inner.additional_bytes_for_with(&messages, tools.as_deref(), &mut seen_chunks);
        let needs_eviction = inner.records.len() >= inner.max_continuations
            || inner.bytes.saturating_add(needed_bytes) > inner.max_bytes;
        if needs_eviction {
            let pinned_count = inner.records.values().filter(|r| r.pinned).count();
            let min_bytes = inner.pinned_plus_record_bytes(&messages, tools.as_deref());
            if pinned_count >= inner.max_continuations || min_bytes > inner.max_bytes {
                if purged {
                    inner.rebuild_pinned_anchors();
                    self.has_pins
                        .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                    self.publish_anchors(&inner);
                }
                self.budget_rejects.fetch_add(1, Ordering::Relaxed);
                if pinned_count >= inner.max_continuations {
                    return Err(ProtocolError::bad_request(format!(
                        "continuation store is full (limit {}); delete unused continuations",
                        inner.max_continuations
                    )));
                }
                return Err(ProtocolError::bad_request(format!(
                    "continuation store byte budget ({} bytes) exceeded",
                    inner.max_bytes
                )));
            }
        }
        // Touch the parent on replicated append so active anchors and branch
        // roots stay hot under unpinned LRU eviction across all ranks identically.
        if let Some(pid) = resolved_parent_id.as_deref() {
            if inner.records.contains_key(pid) {
                let seq = inner.next_crud_seq();
                if let Some(parent) = inner.records.get_mut(pid) {
                    parent.last_crud_seq = seq;
                }
            }
        }
        if needs_eviction {
            // Deterministic CRUD-ordered LRU eviction of oldest unpinned
            // records: ties break on content-addressed `id` so all DP ranks
            // evict the exact same victims in identical order.
            let mut victims: Vec<(u64, String)> = inner
                .records
                .values()
                .filter(|r| !r.pinned)
                .map(|r| (r.last_crud_seq, r.id.clone()))
                .collect();
            victims.sort_unstable();
            let mut evicted = 0u64;
            for (_, victim_id) in victims {
                let add =
                    inner.additional_bytes_for_with(&messages, tools.as_deref(), &mut seen_chunks);
                if inner.records.len() < inner.max_continuations
                    && inner.bytes.saturating_add(add) <= inner.max_bytes
                {
                    break;
                }
                if inner.remove_record(&victim_id).is_some() {
                    evicted = evicted.saturating_add(1);
                }
            }
            if evicted > 0 {
                self.evictions.fetch_add(evicted, Ordering::Relaxed);
            }
        }

        let seq = inner.next_crud_seq();
        let record = ContinuationRecord {
            id: id.clone(),
            name,
            parent_id: resolved_parent_id,
            scope: scope.to_string(),
            messages,
            tools,
            cache_salt_raw: merged_salt_raw,
            pinned,
            pin_keys: basis.pin_keys,
            token_count: basis.token_count,
            ttl_secs,
            expires_at_ms,
            last_crud_seq: seq,
            routing,
        };
        inner.insert_record(record);
        inner.rebuild_pinned_anchors();
        self.has_pins
            .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
        self.publish_anchors(&inner);
        Ok(meta)
    }

    /// List all non-expired continuations visible to `scope` (`GET /v1/continuations`).
    pub(crate) fn list(&self, scope: &str, now_ms: u64) -> Value {
        let mut inner = self.lock();
        if inner.purge_expired(now_ms) {
            inner.rebuild_pinned_anchors();
            self.has_pins
                .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
            self.publish_anchors(&inner);
        }
        let data: Vec<Value> = inner
            .records
            .values()
            .filter(|rec| rec.scope == scope && !rec.is_expired(now_ms))
            .map(ContinuationRecord::metadata_json)
            .collect();
        json!({
            "object": "list",
            "data": data,
        })
    }

    /// Inspect one continuation by ID or alias (`GET /v1/continuations/{id}`).
    pub(crate) fn get(
        &self,
        id_or_name: &str,
        scope: &str,
        now_ms: u64,
    ) -> Result<Value, ProtocolError> {
        let mut inner = self.lock();
        if inner.purge_expired(now_ms) {
            inner.rebuild_pinned_anchors();
            self.has_pins
                .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
            self.publish_anchors(&inner);
        }
        let record = inner
            .resolve_scoped(id_or_name, scope, now_ms)
            .ok_or_else(|| {
                ProtocolError::not_found(format!("continuation {id_or_name:?} not found"))
            })?;
        Ok(record.metadata_json())
    }

    /// Delete (and unpin) one continuation by ID or alias (`DELETE /v1/continuations/{id}`).
    pub(crate) fn delete(
        &self,
        id_or_name: &str,
        scope: &str,
        now_ms: u64,
    ) -> Result<Value, ProtocolError> {
        let mut inner = self.lock();
        if inner.purge_expired(now_ms) {
            inner.rebuild_pinned_anchors();
            self.has_pins
                .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
            self.publish_anchors(&inner);
        }
        let target_id = inner
            .resolve_scoped(id_or_name, scope, now_ms)
            .map(|r| r.id.clone())
            .ok_or_else(|| {
                ProtocolError::not_found(format!("continuation {id_or_name:?} not found"))
            })?;
        inner.remove_record(&target_id);
        inner.rebuild_pinned_anchors();
        self.has_pins
            .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
        self.publish_anchors(&inner);
        Ok(json!({
            "object": "continuation.deleted",
            "id": target_id,
            "deleted": true,
        }))
    }

    /// Expand a delta `POST /v1/chat/completions` body carrying
    /// `"continuation_id"` in place by prepending the continuation's canonical
    /// `messages` (and inheriting `tools` and `cache_salt` when absent).
    ///
    /// Returns `Ok(false)` when `"continuation_id"` is absent/null (zero work
    /// Expand a delta `/v1/chat/completions` body carrying `"continuation_id"`
    /// in place, returning `Ok(None)` when absent/null or `Ok(Some(tokens))`
    /// with the expanded prefix's token count.
    ///
    /// Side-effect-free on `delta_tokens_saved` and stored records: callers
    /// (including speculative pre-prep workers) must call
    /// [`Self::record_delta_tokens_saved`] only when the request is admitted,
    /// so refused or retried speculative shards never double-count.
    pub(crate) fn expand_chat_request_measured(
        &self,
        req: &mut Value,
        scope: &str,
        headers: &str,
        now_ms: u64,
    ) -> Result<Option<u64>, ProtocolError> {
        self.expand_chat_request_measured_with_limit(
            req,
            scope,
            headers,
            now_ms,
            MAX_EXPANDED_BYTES,
        )
    }

    fn expand_chat_request_measured_with_limit(
        &self,
        req: &mut Value,
        scope: &str,
        headers: &str,
        now_ms: u64,
        max_expanded_bytes: usize,
    ) -> Result<Option<u64>, ProtocolError> {
        let Some(obj) = req.as_object_mut() else {
            return Ok(None);
        };
        let Some(cont_val) = obj.get(CONTINUATION_ID_FIELD) else {
            return Ok(None);
        };
        if cont_val.is_null() {
            obj.remove(CONTINUATION_ID_FIELD);
            return Ok(None);
        }
        let Some(cont_key) = cont_val.as_str().filter(|s| !s.is_empty()) else {
            return Err(ProtocolError::bad_request(
                "continuation_id must be a non-empty string",
            ));
        };

        let dispatch::Prefix {
            messages: prefix_msgs,
            tools: prefix_tools,
            salt: prefix_salt,
            token_count: prefix_tokens,
            ..
        } = self
            .chat_prefix(cont_key, scope, now_ms, headers)
            .ok_or_else(|| {
                ProtocolError::not_found(format!("continuation {cont_key:?} not found"))
            })?;

        let delta_msgs: Vec<Value> = match obj.remove("messages") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(arr)) => arr,
            Some(_) => {
                return Err(ProtocolError::bad_request("messages must be an array"));
            }
        };
        if prefix_msgs.len().saturating_add(delta_msgs.len()) > MAX_EXPANDED_MESSAGES {
            return Err(ProtocolError::bad_request(format!(
                "expanded continuation exceeds maximum of {MAX_EXPANDED_MESSAGES} messages"
            )));
        }
        // Measure only the tiny delta array first: mathematically,
        // `json_bytes(prefix ++ delta) <= prefix.total_bytes + json_bytes(delta)`
        // always holds (each separate chunk contributes at least 1 extra byte of
        // `[]`/`,` framing), so steady-state delta turns never re-serialize a
        // 40k-200k token parent prefix, while boundary cases near
        // `max_expanded_bytes` fall back to the exact merged measurement.
        let delta_bytes = json_approx_bytes(&delta_msgs);
        if delta_bytes > max_expanded_bytes {
            return Err(ProtocolError::bad_request(format!(
                "expanded continuation exceeds {max_expanded_bytes}-byte limit"
            )));
        }
        let upper_bound_bytes = prefix_msgs.total_bytes.saturating_add(delta_bytes);
        let mut combined = Vec::with_capacity(prefix_msgs.len() + delta_msgs.len());
        prefix_msgs.flatten_into(&mut combined);
        combined.extend(delta_msgs);
        if upper_bound_bytes > max_expanded_bytes
            && json_approx_bytes(&combined) > max_expanded_bytes
        {
            return Err(ProtocolError::bad_request(format!(
                "expanded continuation exceeds {max_expanded_bytes}-byte limit"
            )));
        }
        obj.insert("messages".into(), Value::Array(combined));

        let tools_missing = obj.get("tools").is_none_or(Value::is_null);
        if tools_missing {
            if let Some(tools) = prefix_tools {
                obj.insert("tools".into(), Value::Array(tools.to_vec()));
            }
        }
        let salt_missing = obj.get(CACHE_SALT_FIELD).is_none_or(Value::is_null);
        if salt_missing {
            if let Some(salt) = prefix_salt {
                obj.insert(CACHE_SALT_FIELD.into(), Value::String(salt));
            }
        }
        obj.remove(CONTINUATION_ID_FIELD);
        Ok(Some(prefix_tokens))
    }

    /// Expand a delta `/v1/chat/completions` request in place and immediately
    /// credit `delta_tokens_saved` (direct/test helper; production pre-prep and
    /// admission paths use [`Self::expand_chat_request_measured`] so refused or
    /// discarded speculative pre-preps never count).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn expand_chat_request(
        &self,
        req: &mut Value,
        scope: &str,
        headers: &str,
        now_ms: u64,
    ) -> Result<bool, ProtocolError> {
        match self.expand_chat_request_measured(req, scope, headers, now_ms)? {
            Some(prefix_tokens) => {
                self.record_delta_tokens_saved(prefix_tokens);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

impl StoreInner {
    #[inline]
    fn resolve_alias(&self, scope: &str, alias: &str) -> Option<&str> {
        self.names.get(scope)?.get(alias).map(String::as_str)
    }

    pub(super) fn insert_alias(&mut self, scope: &str, alias: String, id: String) {
        if let Some(scoped) = self.names.get_mut(scope) {
            scoped.insert(alias, id);
        } else {
            let mut scoped = HashMap::new();
            scoped.insert(alias, id);
            self.names.insert(scope.to_string(), scoped);
        }
    }

    fn remove_alias_if_matching(&mut self, scope: &str, alias: &str, id: &str) {
        let remove_scope = if let Some(scoped) = self.names.get_mut(scope) {
            if scoped.get(alias).map(String::as_str) == Some(id) {
                scoped.remove(alias);
            }
            scoped.is_empty()
        } else {
            false
        };
        if remove_scope {
            self.names.remove(scope);
        }
    }

    fn resolve_scoped(
        &self,
        id_or_name: &str,
        scope: &str,
        now_ms: u64,
    ) -> Option<&ContinuationRecord> {
        if let Some(rec) = self.records.get(id_or_name) {
            return (rec.scope == scope && !rec.is_expired(now_ms)).then_some(rec);
        }
        let id = self.resolve_alias(scope, id_or_name)?;
        let rec = self.records.get(id)?;
        (rec.scope == scope && !rec.is_expired(now_ms)).then_some(rec)
    }

    fn additional_bytes_for_with(
        &self,
        messages: &MessageNode,
        tools: Option<&SharedTools>,
        seen_chunks: &mut HashSet<u64, crate::serve::SlotBuildHasher>,
    ) -> usize {
        seen_chunks.clear();
        let mut added = 0usize;
        let mut cur = Some(messages);
        while let Some(node) = cur {
            if seen_chunks.insert(node.chunk_id) && !self.chunk_refs.contains_key(&node.chunk_id) {
                added = added.saturating_add(node.delta_bytes);
            }
            cur = node.parent.as_deref();
        }
        if let Some(t) = tools {
            if !self.tools_refs.contains_key(&t.tools_id) {
                added = added.saturating_add(t.bytes);
            }
        }
        added
    }

    fn pinned_plus_record_bytes(
        &self,
        messages: &MessageNode,
        tools: Option<&SharedTools>,
    ) -> usize {
        let mut total = 0usize;
        let mut seen_chunks = HashSet::with_hasher(crate::serve::SlotBuildHasher::default());
        let mut seen_tools = HashSet::with_hasher(crate::serve::SlotBuildHasher::default());
        let mut charge_chain = |head: &MessageNode, t_opt: Option<&SharedTools>| {
            let mut cur = Some(head);
            while let Some(node) = cur {
                if seen_chunks.insert(node.chunk_id) {
                    total = total.saturating_add(node.delta_bytes);
                }
                cur = node.parent.as_deref();
            }
            if let Some(t) = t_opt {
                if seen_tools.insert(t.tools_id) {
                    total = total.saturating_add(t.bytes);
                }
            }
        };
        for rec in self.records.values().filter(|r| r.pinned) {
            charge_chain(&rec.messages, rec.tools.as_deref());
        }
        charge_chain(messages, tools);
        total
    }

    fn insert_record(&mut self, record: ContinuationRecord) {
        let mut cur = Some(record.messages.as_ref());
        while let Some(node) = cur {
            let entry = self
                .chunk_refs
                .entry(node.chunk_id)
                .or_insert((0, node.delta_bytes));
            if entry.0 == 0 {
                self.bytes = self.bytes.saturating_add(node.delta_bytes);
            }
            entry.0 += 1;
            cur = node.parent.as_deref();
        }
        if let Some(tools) = record.tools.as_deref() {
            let entry = self
                .tools_refs
                .entry(tools.tools_id)
                .or_insert((0, tools.bytes));
            if entry.0 == 0 {
                self.bytes = self.bytes.saturating_add(tools.bytes);
            }
            entry.0 += 1;
        }
        if let Some(alias) = record.name.as_ref() {
            self.insert_alias(&record.scope, alias.clone(), record.id.clone());
        }
        self.records.insert(record.id.clone(), record);
    }

    fn remove_record(&mut self, id: &str) -> Option<ContinuationRecord> {
        let removed = self.records.remove(id)?;
        let mut cur = Some(removed.messages.as_ref());
        while let Some(node) = cur {
            if let Some((count, bytes)) = self.chunk_refs.get_mut(&node.chunk_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    let freed = *bytes;
                    self.chunk_refs.remove(&node.chunk_id);
                    self.bytes = self.bytes.saturating_sub(freed);
                }
            }
            cur = node.parent.as_deref();
        }
        if let Some(tools) = removed.tools.as_deref() {
            if let Some((count, bytes)) = self.tools_refs.get_mut(&tools.tools_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    let freed = *bytes;
                    self.tools_refs.remove(&tools.tools_id);
                    self.bytes = self.bytes.saturating_sub(freed);
                }
            }
        }
        if let Some(alias) = removed.name.as_ref() {
            self.remove_alias_if_matching(&removed.scope, alias, id);
        }
        Some(removed)
    }

    fn purge_expired(&mut self, now_ms: u64) -> bool {
        // Admission may snapshot pins several times per wave. Only walk the
        // store when a deadline is due; mutations already rebuild the pin set.
        if self.next_expiry_ms.is_none_or(|deadline| now_ms < deadline) {
            return false;
        }
        let expired_ids: Vec<String> = self
            .records
            .iter()
            .filter(|(_, rec)| rec.is_expired(now_ms))
            .map(|(id, _)| id.clone())
            .collect();
        if expired_ids.is_empty() {
            return false;
        }
        for id in expired_ids {
            self.remove_record(&id);
        }
        true
    }

    fn rebuild_pinned_anchors(&mut self) {
        // Publish the unfiltered inventory after CRUD; has_pins reports the
        // existence of possible keys even after a later read filters all out.
        self.refresh_pins(0);
    }

    fn refresh_pins(&mut self, now_ms: u64) {
        let mut set = HashSet::new();
        self.next_expiry_ms = None;
        self.pins_from_ms = 0;
        self.pins_until_ms = None;
        for rec in self.records.values() {
            if let Some(expiry) = rec.expires_at_ms {
                self.next_expiry_ms = Some(self.next_expiry_ms.unwrap_or(u64::MAX).min(expiry));
            }
            if !rec.pinned || rec.pin_keys.is_empty() {
                continue;
            }
            if let Some(expiry) = rec.expires_at_ms {
                if expiry <= now_ms {
                    self.pins_from_ms = self.pins_from_ms.max(expiry);
                    continue;
                }
                self.pins_until_ms = Some(self.pins_until_ms.unwrap_or(u64::MAX).min(expiry));
            }
            set.extend(rec.pin_keys.iter().copied());
        }
        self.pinned_anchors = Arc::new(set);
    }
}

/// Fast raw-byte check used by `raw_body_cache` to fall back cleanly whenever
/// a request carries `"continuation_id"`.
#[inline]
pub(crate) fn raw_body_mentions_continuation_id(body: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"\"continuation_id\"";
    body.windows(NEEDLE.len()).any(|w| w == NEEDLE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::StateArm;
    use crate::serve::tests::{
        declare_restore_graph, pooled_hit_serving, response_body, run_handle_request_raw,
        store_pooled_entry,
    };

    #[test]
    fn pin_snapshot_tracks_replaced_deleted_and_saturated_deadlines() {
        let store = ContinuationStore::default();
        let put = |name: &str, key: u8, ttl: Option<u64>| {
            store
                .create_or_append(
                    &json!({
                        "name": name,
                        "messages": [{"role": "user", "content": name}],
                        "pinned": true,
                        "ttl_secs": ttl
                    }),
                    None,
                    "scope",
                    "",
                    100,
                    |_, _, _, _, _| PinBasis {
                        token_count: 16,
                        pin_keys: vec![([key; 32], [key; 16])],
                    },
                )
                .unwrap();
        };
        put("permanent", 1, None);
        put("late", 2, Some(8));
        put("early", 3, Some(1));
        put("late", 2, Some(2));
        put("saturated", 4, Some(u64::MAX));
        let keys = |now| store.snapshot_pinned_anchors(now).unwrap();
        let before = keys(1_099);
        assert_eq!(before.len(), 4);
        let after = keys(1_100);
        assert!(!after.contains(&([3; 32], [3; 16])));
        assert!(Arc::ptr_eq(&after, &keys(2_099)));
        assert_eq!(keys(1_099), before);
        assert!(store.get("early", "scope", 1_099).is_ok());
        assert!(keys(2_099).contains(&([2; 32], [2; 16])));
        assert!(!keys(2_100).contains(&([2; 32], [2; 16])));
        store.delete("permanent", "scope", 2_101).unwrap();
        assert!(keys(u64::MAX - 1).contains(&([4; 32], [4; 16])));
        assert!(store.snapshot_pinned_anchors(u64::MAX).is_none());
    }

    #[test]
    fn world_pin_inventory_ignores_rank_local_clock_skew() {
        let clock = Arc::new(crate::rank_group::continuation_clock::WorldContinuationClock::new());
        let store = ContinuationStore::new(Some(Arc::clone(&clock)));
        store
            .create_or_append(
                &json!({"name":"root","messages":[{"role":"user","content":"repo"}],
                    "pinned":true,"ttl_secs":1}),
                None,
                "scope",
                "",
                100,
                |_, _, _, _, _| PinBasis {
                    token_count: 16,
                    pin_keys: vec![([1; 32], [2; 16])],
                },
            )
            .unwrap();
        clock.set_clock_ms(1_099);
        assert!(store.snapshot_pinned_anchors(80_000).is_some());
        clock.set_clock_ms(1_100);
        assert!(store.snapshot_pinned_anchors(1).is_none());
        assert!(store.get("root", "scope", 1_099).is_ok());
    }

    #[test]
    fn continuation_store_crud_cow_append_scoping_ttl_and_delta_expansion() {
        let store = ContinuationStore::default();
        let tools = json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}}
        ]);

        // 1. Create named root anchor with tools + cache_salt + TTL.
        let created = store
            .create_or_append(
                &json!({
                    "name": "repo:ember@31e4db704",
                    "messages": [{"role": "system", "content": "canonical repo context"}],
                    "tools": tools,
                    "cache_salt": "team-a",
                    "pinned": true,
                    "ttl_secs": 60
                }),
                None,
                "scope-1",
                "",
                1_000,
                |msgs, _, _, _, _| PinBasis {
                    token_count: msgs.len() * 100,
                    pin_keys: vec![([7u8; 32], [9u8; 16])],
                },
            )
            .expect("create root anchor");
        let root_id = created["id"].as_str().unwrap().to_string();
        assert!(root_id.starts_with("cont-"));
        assert_eq!(created["name"], "repo:ember@31e4db704");
        assert_eq!(created["message_count"], 1);
        assert_eq!(created["token_count"], 100);
        assert_eq!(created["pinned"], true);
        assert_eq!(created["has_tools"], true);
        assert!(store.snapshot_pinned_anchors(1_000).is_some());
        assert_eq!(store.anchors_active(), 1);

        // Cross-scope lookup must fail with 404.
        assert_eq!(
            store
                .get(&root_id, "scope-other", 1_000)
                .unwrap_err()
                .status,
            404
        );

        // 2. CoW append child by alias without resending root messages or tools.
        let child = store
            .create_or_append(
                &json!({
                    "messages": [{"role": "user", "content": "fix bug #1"}],
                    "pinned": false
                }),
                Some("repo:ember@31e4db704"),
                "scope-1",
                "",
                2_000,
                |msgs, tools_opt, _, _, _| {
                    assert_eq!(msgs.len(), 2);
                    assert!(tools_opt.is_some());
                    PinBasis {
                        token_count: 150,
                        pin_keys: Vec::new(),
                    }
                },
            )
            .expect("append child");
        let child_id = child["id"].as_str().unwrap().to_string();
        assert_ne!(child_id, root_id);
        assert_eq!(child["parent_id"], root_id);
        assert_eq!(child["message_count"], 2);
        assert_eq!(child["has_tools"], true);
        assert_eq!(store.anchors_active(), 1, "unpinned child adds no anchor");

        // 3. Delta chat expansion prepends prefix, inherits tools + cache_salt,
        //    and leaves tool_choice intact.
        let mut delta_req = json!({
            "continuation_id": child_id,
            "messages": [{"role": "assistant", "content": "working"}, {"role": "user", "content": "next"}],
            "tool_choice": "auto"
        });
        assert!(store
            .expand_chat_request(&mut delta_req, "scope-1", "", 3_000)
            .unwrap());
        assert!(delta_req.get("continuation_id").is_none());
        assert_eq!(delta_req["messages"].as_array().unwrap().len(), 4);
        assert_eq!(
            delta_req["messages"][0]["content"],
            "canonical repo context"
        );
        assert_eq!(delta_req["messages"][1]["content"], "fix bug #1");
        assert_eq!(delta_req["messages"][3]["content"], "next");
        assert_eq!(delta_req["tools"], tools);
        assert_eq!(delta_req["cache_salt"], "team-a");
        assert_eq!(
            store.delta_tokens_saved(),
            150,
            "delta expansion saves the continuation prefix's token count"
        );

        // 4. Background expiry filters the pin; GET purges the root.
        assert!(store.snapshot_pinned_anchors(61_000).is_none());
        assert_eq!(store.anchors_active(), 0);
        assert_eq!(
            store
                .get("repo:ember@31e4db704", "scope-1", 61_000)
                .unwrap_err()
                .status,
            404
        );
        // Child without TTL survives until explicitly deleted.
        assert!(store.get(&child_id, "scope-1", 61_000).is_ok());
        let deleted = store.delete(&child_id, "scope-1", 61_000).unwrap();
        assert_eq!(deleted["deleted"], true);
        assert_eq!(
            store.list("scope-1", 61_000)["data"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.delta_tokens_saved(), 150);
    }

    #[test]
    fn telemetry_gauge_filters_expired_pinned_anchor_without_destroying_record() {
        let store = ContinuationStore::default();
        let created = store
            .create_or_append(
                &json!({
                    "messages": [{"role": "user", "content": "short"}],
                    "pinned": true,
                    "ttl_secs": 1
                }),
                None,
                "scope-telemetry",
                "",
                1_000,
                |_, _, _, _, _| PinBasis {
                    token_count: 42,
                    pin_keys: Vec::new(),
                },
            )
            .expect("create keyless pinned anchor");
        let id = created["id"].as_str().unwrap().to_string();
        assert!(
            store.snapshot_pinned_anchors(1_000).is_none(),
            "a keyless anchor registers no KV keys"
        );
        assert_eq!(store.anchors_active(), 1);
        assert_eq!(
            store.anchors_active_at(1_500),
            1,
            "not expired before ttl_secs"
        );
        assert_eq!(
            store.anchors_active_at(2_001),
            0,
            "telemetry scrape must filter expired keyless pinned anchors to 0"
        );
        assert_eq!(store.anchors_active(), 0);
        // Non-destructive (#37394): a delayed stamped request at t=1_500 must
        // still observe the record intact after the t=2_001 scrape.
        assert!(
            store.get(&id, "scope-telemetry", 1_500).is_ok(),
            "read-only telemetry scrape must not destroy delayed stamped records"
        );

        // Speculative measured expansion must not credit delta_tokens_saved
        // until the caller commits admission.
        let mut req = json!({
            "continuation_id": id,
            "messages": [{"role": "user", "content": "delta"}]
        });
        let saved = store
            .expand_chat_request_measured(&mut req, "scope-telemetry", "", 1_500)
            .expect("measured expand")
            .expect("should report prefix token count");
        assert_eq!(saved, 42);
        assert_eq!(
            store.delta_tokens_saved(),
            0,
            "speculative measured expansion must not mutate delta_tokens_saved"
        );
        store.record_delta_tokens_saved(saved);
        assert_eq!(store.delta_tokens_saved(), 42);
    }

    #[test]
    fn pinned_brain_anchor_survives_idle_vram_and_host_vmm_eviction_until_unpinned() {
        let page_tokens = 16usize;
        let mut serving = pooled_hit_serving(page_tokens, 16);
        declare_restore_graph(&mut serving);

        let anchor_tokens: Vec<u32> = (100..100 + 64).collect(); // 4 pages
        let disposable_tokens: Vec<u32> = (500..500 + 64).collect(); // 4 pages

        let _anchor_lease = store_pooled_entry(
            &mut serving,
            anchor_tokens.clone(),
            1,
            64,
            8,
            StateArm::Dense,
        );
        let _disposable_lease =
            store_pooled_entry(&mut serving, disposable_tokens, 2, 64, 8, StateArm::Dense);
        assert_eq!(serving.cached.len(), 2);

        // Pin the anchor via the real HTTP `POST /v1/continuations` route!
        let create_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name": "brain-root",
                "messages": [{"role": "user", "content": "anchor"}],
                "pinned": true,
                "pin_token_ids": anchor_tokens,
            }))
            .unwrap(),
            "",
        );
        assert!(
            create_reply.starts_with("HTTP/1.1 201 Created\r\n"),
            "got: {create_reply}"
        );
        let created = response_body(&create_reply);
        assert_eq!(created["pinned"], true);
        assert_eq!(created["token_count"], 64);

        // Drop the caller-side tail leases so only the resident cache entries
        // hold pages (4 pages each out of the 256-page pool → 248 free).
        drop(_anchor_lease);
        drop(_disposable_lease);
        assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 248);

        // Request eviction until all 256 pages are free (need 8 pages):
        // ONLY the unpinned entry (slot 2, 4 pages) may be evicted; the pinned
        // brain anchor (slot 1, 4 pages) MUST survive!
        let evicted = serving.evict_idle_prefixes_until(256);
        assert_eq!(evicted, 1, "only the unpinned prefix may be evicted");
        assert_eq!(serving.cached.len(), 1);
        assert_eq!(
            serving.cached[0].slot, 1,
            "pinned brain anchor must remain resident"
        );
        assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 252);

        // Deleting the continuation unpins the anchor so subsequent pressure
        // reclaims it cleanly.
        let del_reply = run_handle_request_raw(
            &mut serving,
            "DELETE",
            "/v1/continuations/brain-root",
            Vec::new(),
            "",
        );
        assert!(
            del_reply.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {del_reply}"
        );
        let evicted_after_unpin = serving.evict_idle_prefixes_until(256);
        assert_eq!(evicted_after_unpin, 1);
        assert!(serving.cached.is_empty());
        assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 256);
    }

    #[test]
    fn http_delta_chat_continuation_matches_full_prompt_token_count() {
        let mut serving = crate::serve::tests::replay_serving(false, &[1], true);

        // 1. Create root anchor + append turn 1 via HTTP routes.
        let root_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name": "repo:ember@main",
                "messages": [{"role": "system", "content": "shared institutional repo map"}]
            }))
            .unwrap(),
            "",
        );
        assert!(
            root_reply.starts_with("HTTP/1.1 201 Created\r\n"),
            "got: {root_reply}"
        );
        let root_id = response_body(&root_reply)["id"]
            .as_str()
            .unwrap()
            .to_string();

        let child_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            &format!("/v1/continuations/{root_id}/append"),
            serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "inspect cache eviction"}]
            }))
            .unwrap(),
            "",
        );
        assert!(
            child_reply.starts_with("HTTP/1.1 201 Created\r\n"),
            "got: {child_reply}"
        );
        let child_id = response_body(&child_reply)["id"]
            .as_str()
            .unwrap()
            .to_string();

        // GET list and GET by id both succeed deterministically.
        let list_reply =
            run_handle_request_raw(&mut serving, "GET", "/v1/continuations", Vec::new(), "");
        assert!(list_reply.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(
            response_body(&list_reply)["data"].as_array().unwrap().len(),
            2
        );

        // 2. Compare a compact delta chat turn against the full expanded turn.
        let delta_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/chat/completions",
            serde_json::to_vec(&json!({
                "continuation_id": child_id,
                "messages": [
                    {"role": "assistant", "content": "checking"},
                    {"role": "user", "content": "continue"}
                ],
                "max_tokens": 1
            }))
            .unwrap(),
            "",
        );
        assert!(
            delta_reply.starts_with("HTTP/1.1 200 OK\r\n"),
            "delta chat failed: {delta_reply}"
        );
        let full_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/chat/completions",
            serde_json::to_vec(&json!({
                "messages": [
                    {"role": "system", "content": "shared institutional repo map"},
                    {"role": "user", "content": "inspect cache eviction"},
                    {"role": "assistant", "content": "checking"},
                    {"role": "user", "content": "continue"}
                ],
                "max_tokens": 1
            }))
            .unwrap(),
            "",
        );
        assert!(
            full_reply.starts_with("HTTP/1.1 200 OK\r\n"),
            "full chat failed: {full_reply}"
        );
        assert_eq!(
            response_body(&delta_reply)["usage"]["prompt_tokens"],
            response_body(&full_reply)["usage"]["prompt_tokens"],
            "delta continuation turn must tokenize to the exact same prompt_tokens as full history"
        );

        // Unknown continuation returns 404 cleanly.
        let miss_reply = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/chat/completions",
            serde_json::to_vec(&json!({
                "continuation_id": "cont-does-not-exist",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }))
            .unwrap(),
            "",
        );
        assert!(
            miss_reply.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "got: {miss_reply}"
        );
    }

    #[test]
    fn bounded_unpinned_lru_evicts_oldest_on_count_and_byte_limits() {
        let basis = |msgs: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     _: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: msgs.len() * 100,
            pin_keys: Vec::new(),
        };

        // 1. Count limit: oldest unpinned records are evicted in CRUD order,
        //    never returning 400 while unpinned capacity exists.
        let count_store = ContinuationStore::with_limits(None, 3, 1 << 20);
        let mut ids = Vec::new();
        for i in 0..6 {
            let meta = count_store
                .create_or_append(
                    &json!({"messages": [{"role": "user", "content": format!("msg-{i}")}]}),
                    None,
                    "s",
                    "",
                    1_000 + i as u64,
                    basis,
                )
                .expect("unpinned count eviction must never 400");
            ids.push(meta["id"].as_str().unwrap().to_string());
            assert!(count_store.stored_count() <= 3);
        }
        assert_eq!(count_store.stored_count(), 3);
        for old in &ids[..3] {
            assert_eq!(count_store.get(old, "s", 2_000).unwrap_err().status, 404);
        }
        for live in &ids[3..] {
            assert!(count_store.get(live, "s", 2_000).is_ok());
        }

        // 2. Byte limit: inserting a record whose bytes exceed remaining budget
        //    evicts oldest unpinned records until it fits cleanly.
        let payload = "x".repeat(400);
        let probe_bytes =
            json_approx_bytes(&[json!({"role": "user", "content": format!("{payload}-0")})]);
        let byte_budget = probe_bytes * 2 + 64;
        let byte_store = ContinuationStore::with_limits(None, 64, byte_budget);
        let mut byte_ids = Vec::new();
        for i in 0..5 {
            let meta = byte_store
                .create_or_append(
                    &json!({"messages": [{"role": "user", "content": format!("{payload}-{i}")}]}),
                    None,
                    "s",
                    "",
                    1_000 + i as u64,
                    basis,
                )
                .expect("unpinned byte eviction must never 400");
            byte_ids.push(meta["id"].as_str().unwrap().to_string());
            assert!(
                byte_store.stored_bytes() <= byte_budget,
                "stored_bytes {} exceeded budget {}",
                byte_store.stored_bytes(),
                byte_budget
            );
        }
        assert_eq!(byte_store.stored_count(), 2);
        assert_eq!(
            byte_store.get(&byte_ids[0], "s", 2_000).unwrap_err().status,
            404
        );
        assert_eq!(
            byte_store.get(&byte_ids[1], "s", 2_000).unwrap_err().status,
            404
        );
        assert_eq!(
            byte_store.get(&byte_ids[2], "s", 2_000).unwrap_err().status,
            404
        );
        assert!(byte_store.get(&byte_ids[3], "s", 2_000).is_ok());
        assert!(byte_store.get(&byte_ids[4], "s", 2_000).is_ok());
    }

    #[test]
    fn pinned_anchors_survive_eviction_and_fail_closed_without_partial_eviction() {
        let basis = |_: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     pin: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: 128,
            pin_keys: if pin {
                vec![([0x77; 32], [0x42; 16])]
            } else {
                Vec::new()
            },
        };

        // Count pressure: 2 pinned + 1 unpinned in a 3-slot store.
        let store = ContinuationStore::with_limits(None, 3, 1 << 20);
        let pin_a = store
            .create_or_append(
                &json!({"name": "pin-a", "pinned": true, "messages": [{"role": "system", "content": "A"}]}),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let pin_b = store
            .create_or_append(
                &json!({"name": "pin-b", "pinned": true, "messages": [{"role": "system", "content": "B"}]}),
                None,
                "s",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let unpinned_1 = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "u1"}]}),
                None,
                "s",
                "",
                1_002,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let unpinned_2 = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "u2"}]}),
                None,
                "s",
                "",
                1_003,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(store.stored_count(), 3);
        assert!(
            store.get(&pin_a, "s", 2_000).is_ok(),
            "pinned A must survive"
        );
        assert!(
            store.get(&pin_b, "s", 2_000).is_ok(),
            "pinned B must survive"
        );
        assert_eq!(
            store.get(&unpinned_1, "s", 2_000).unwrap_err().status,
            404,
            "unpinned 1 evicted to make room for unpinned 2"
        );
        assert!(store.get(&unpinned_2, "s", 2_000).is_ok());

        // Byte pressure fail-closed: pinned anchor + incoming record exceed
        // max_bytes -> returns 400 AND does NOT partially evict innocent unpinned records.
        let pin_payload = "p".repeat(300);
        let pin_bytes = json_approx_bytes(&[json!({"role": "system", "content": &pin_payload})]);
        let small_bytes = json_approx_bytes(&[json!({"role": "user", "content": "tiny"})]);
        let tight = ContinuationStore::with_limits(None, 8, pin_bytes + small_bytes + 64);
        let pin_id = tight
            .create_or_append(
                &json!({"pinned": true, "messages": [{"role": "system", "content": &pin_payload}]}),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let keep_id = tight
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "tiny"}]}),
                None,
                "s",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let bytes_before = tight.stored_bytes();
        let oversized = "z".repeat(400);
        let err = tight
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": &oversized}]}),
                None,
                "s",
                "",
                1_002,
                basis,
            )
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert!(tight.get(&pin_id, "s", 2_000).is_ok());
        assert!(
            tight.get(&keep_id, "s", 2_000).is_ok(),
            "rejected insert must not partially evict innocent unpinned records"
        );
        assert_eq!(tight.stored_bytes(), bytes_before);
    }

    #[test]
    fn replicated_append_touches_parent_lru_and_deduplicates_cow_chain_bytes() {
        let basis = |msgs: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     _: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: msgs.len() * 64,
            pin_keys: Vec::new(),
        };

        // 1. Replicated append touches parent LRU so active Tier-A stays hot
        //    ahead of an idle sibling created later.
        let store = ContinuationStore::with_limits(None, 3, 1 << 20);
        let shared_sys = "S".repeat(20_000);
        let shared_tools = json!([{"type": "function", "function": {"name": "read_file", "description": "T".repeat(10_000)}}]);
        let tier_a = store
            .create_or_append(
                &json!({
                    "messages": [{"role": "system", "content": &shared_sys}],
                    "tools": &shared_tools,
                }),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let root_bytes = store.stored_bytes();
        let idle = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "idle-entry"}]}),
                None,
                "s",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        // Append to tier_a: touches tier_a's crud_seq above idle, and charges
        // ONLY the tiny delta message bytes (not 20 KB system + 10 KB tools again!).
        let bytes_before_child = store.stored_bytes();
        let child = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "delta-1"}]}),
                Some(&tier_a),
                "s",
                "",
                1_002,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let delta_charged = store.stored_bytes() - bytes_before_child;
        assert!(
            delta_charged < 256,
            "CoW append must charge only delta bytes, got {delta_charged} (root={root_bytes})"
        );

        // Inserting one more record evicts `idle` (oldest), NOT `tier_a`!
        let _extra = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "extra"}]}),
                None,
                "s",
                "",
                1_003,
                basis,
            )
            .unwrap();
        assert_eq!(store.get(&idle, "s", 2_000).unwrap_err().status, 404);
        assert!(
            store.get(&tier_a, "s", 2_000).is_ok(),
            "parent touched by append must stay hot ahead of idle sibling"
        );
        assert!(store.get(&child, "s", 2_000).is_ok());

        // 2. Deleting parent while child survives keeps shared root chunk + tools
        //    charged until child is also deleted, then drops cleanly to 0.
        let bytes_with_both = store.stored_bytes();
        store.delete(&tier_a, "s", 2_000).unwrap();
        assert_eq!(
            store.stored_bytes(),
            bytes_with_both,
            "shared chunks stay charged while child holds references"
        );
        let mut req =
            json!({"continuation_id": &child, "messages": [{"role": "user", "content": "tail"}]});
        assert!(store.expand_chat_request(&mut req, "s", "", 2_000).unwrap());
        assert_eq!(req["messages"].as_array().unwrap().len(), 3);
        assert!(req["tools"].is_array());

        store.delete(&child, "s", 2_000).unwrap();
        let remaining = store.list("s", 2_000)["data"].as_array().unwrap().clone();
        for item in remaining {
            store
                .delete(item["id"].as_str().unwrap(), "s", 2_000)
                .unwrap();
        }
        assert_eq!(store.stored_count(), 0);
        assert_eq!(
            store.stored_bytes(),
            0,
            "deduplicated byte accounting must return cleanly to 0 when empty"
        );
    }

    #[test]
    fn four_rank_crud_determinism_under_asymmetric_rank0_reads() {
        let basis = |msgs: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     pin: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: msgs.len() * 32,
            pin_keys: if pin {
                vec![([0xAA; 32], [msgs.len() as u8; 16])]
            } else {
                Vec::new()
            },
        };
        let ranks: Vec<ContinuationStore> = (0..4)
            .map(|_| ContinuationStore::with_limits(None, 8, 4_096))
            .collect();

        // Create one pinned root + 40 unpinned records/appends across all 4 ranks,
        // while ONLY rank 0 serves heavy read traffic (lookup_routing, expand,
        // snapshot_pinned_anchors, anchors_active_at).
        let root_body = json!({
            "name": "fleet-anchor",
            "pinned": true,
            "messages": [{"role": "system", "content": "shared-anchor"}]
        });
        let mut root_ids = Vec::new();
        for r in &ranks {
            let m = r
                .create_or_append(&root_body, None, "s", "", 1_000, basis)
                .unwrap();
            root_ids.push(m["id"].as_str().unwrap().to_string());
        }
        let root_id = &root_ids[0];
        assert!(root_ids.iter().all(|id| id == root_id));

        for step in 0..40u64 {
            let now = 1_000 + step * 10;
            let parent = if step % 3 == 0 {
                Some(root_id.as_str())
            } else {
                None
            };
            let payload = format!("turn-payload-{step}-{}", "q".repeat(180));
            let body = json!({"messages": [{"role": "user", "content": payload}]});
            let mut step_ids = Vec::new();
            for r in &ranks {
                let m = r
                    .create_or_append(&body, parent, "s", "", now, basis)
                    .unwrap();
                step_ids.push(m["id"].as_str().unwrap().to_string());
            }
            assert!(step_ids.iter().all(|id| id == &step_ids[0]));

            // Asymmetric reads on rank 0 ONLY: must NEVER perturb LRU order!
            let _ = ranks[0].lookup_routing(&step_ids[0], "s", now);
            let _ = ranks[0].snapshot_pinned_anchors(now);
            let _ = ranks[0].anchors_active_at(now);
            let mut delta = json!({"continuation_id": &step_ids[0], "messages": [{"role": "user", "content": "probe"}]});
            let _ = ranks[0].expand_chat_request_measured(&mut delta, "s", "", now);
        }

        let r0_list = ranks[0].list("s", 5_000);
        let r0_bytes = ranks[0].stored_bytes();
        let r0_count = ranks[0].stored_count();
        assert!(r0_count <= 8);
        assert!(r0_bytes <= 4_096);
        for (rank_idx, r) in ranks.iter().enumerate().skip(1) {
            assert_eq!(
                r.list("s", 5_000),
                r0_list,
                "rank {rank_idx} diverged from rank 0 after CRUD-ordered LRU eviction"
            );
            assert_eq!(r.stored_bytes(), r0_bytes);
            assert_eq!(r.stored_count(), r0_count);
        }
    }

    #[test]
    fn deep_cow_append_chain_drops_iteratively_without_stack_overflow() {
        let basis = |msgs: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     _: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: msgs.len() * 16,
            pin_keys: Vec::new(),
        };
        let store = ContinuationStore::with_limits(None, 600, 64 << 20);
        let mut cur_id = store
            .create_or_append(
                &json!({"messages": [{"role": "system", "content": "deep-root"}]}),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        for i in 0..512 {
            cur_id = store
                .create_or_append(
                    &json!({"messages": [{"role": "user", "content": format!("step-{i}")}]}),
                    Some(&cur_id),
                    "s",
                    "",
                    1_001 + i as u64,
                    basis,
                )
                .unwrap()["id"]
                .as_str()
                .unwrap()
                .to_string();
        }
        assert_eq!(store.stored_count(), 513);
        let mut req =
            json!({"continuation_id": &cur_id, "messages": [{"role": "user", "content": "final"}]});
        assert!(store.expand_chat_request(&mut req, "s", "", 5_000).unwrap());
        assert_eq!(req["messages"].as_array().unwrap().len(), 514);
        // Linear byte growth (~100 KB), NOT O(N^2) (~13 MB):
        assert!(
            store.stored_bytes() < 64 * 1024,
            "deep CoW chain must store linear bytes, got {}",
            store.stored_bytes()
        );
        drop(store);
    }

    #[test]
    fn continuation_store_metric_handles_track_count_bytes_evictions_and_budget_rejects() {
        let basis = |msgs: &[Value],
                     _: Option<&[Value]>,
                     _: Option<CacheSalt>,
                     pin: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: msgs.len() * 32,
            pin_keys: if pin {
                vec![([0x55; 32], [0x11; 16])]
            } else {
                Vec::new()
            },
        };
        let store = ContinuationStore::with_limits(None, 2, 1 << 20);
        let count_h = store.stored_count_handle();
        let bytes_h = store.stored_bytes_handle();
        let evict_h = store.evictions_handle();
        let reject_h = store.budget_rejects_handle();

        assert_eq!(count_h.load(Ordering::Relaxed), 0);
        assert_eq!(bytes_h.load(Ordering::Relaxed), 0);
        assert_eq!(evict_h.load(Ordering::Relaxed), 0);
        assert_eq!(reject_h.load(Ordering::Relaxed), 0);

        let pin_id = store
            .create_or_append(
                &json!({"pinned": true, "messages": [{"role": "system", "content": "anchor"}]}),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(count_h.load(Ordering::Relaxed), 1);
        assert_eq!(bytes_h.load(Ordering::Relaxed), store.stored_bytes() as u64);

        let u1 = store
            .create_or_append(
                &json!({"ttl_secs": 5, "messages": [{"role": "user", "content": "first"}]}),
                Some(&pin_id),
                "s",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(count_h.load(Ordering::Relaxed), 2);
        assert_eq!(bytes_h.load(Ordering::Relaxed), store.stored_bytes() as u64);
        assert_eq!(evict_h.load(Ordering::Relaxed), 0);

        // Inserting a second unpinned record evicts `u1` via LRU.
        let pin2_id = store
            .create_or_append(
                &json!({"pinned": true, "messages": [{"role": "user", "content": "second-pin"}]}),
                None,
                "s",
                "",
                1_002,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(count_h.load(Ordering::Relaxed), 2);
        assert_eq!(bytes_h.load(Ordering::Relaxed), store.stored_bytes() as u64);
        assert_eq!(evict_h.load(Ordering::Relaxed), 1);
        assert_eq!(store.get(&u1, "s", 1_003).unwrap_err().status, 404);

        // Both slots are now pinned -> next insert fails closed (400) and increments budget_rejects.
        let err = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "overflow"}]}),
                None,
                "s",
                "",
                1_003,
                basis,
            )
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(reject_h.load(Ordering::Relaxed), 1);
        assert_eq!(count_h.load(Ordering::Relaxed), 2);

        // Explicit deletes return live gauges cleanly to 0 while keeping counters monotonic.
        store.delete(&pin_id, "s", 1_004).unwrap();
        store.delete(&pin2_id, "s", 1_005).unwrap();
        assert_eq!(count_h.load(Ordering::Relaxed), 0);
        assert_eq!(bytes_h.load(Ordering::Relaxed), 0);
        assert_eq!(evict_h.load(Ordering::Relaxed), 1);
        assert_eq!(reject_h.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn json_approx_bytes_matches_serde_and_expand_enforces_exact_cap_boundary() {
        let samples = vec![
            vec![],
            vec![json!({"role": "user", "content": "hello"})],
            vec![
                json!({"role": "system", "content": "escaped \"quotes\" & \n utf8 🚀"}),
                json!({"role": "user", "content": "second"}),
            ],
        ];
        for sample in &samples {
            assert_eq!(
                json_approx_bytes(sample),
                serde_json::to_vec(sample).unwrap().len()
            );
        }

        // Verify upper-bound invariant across a multi-chunk CoW append chain:
        // merged exact length is strictly <= sum of chunk lengths, so delta turns
        // whose `prefix.total_bytes + delta_bytes > limit` by 2 bytes of chunk
        // framing still succeed via the exact slow-path check, while deltas
        // genuinely exceeding `limit` (or whose delta alone exceeds `limit`) fail
        // closed with 400.
        let store = ContinuationStore::default();
        let basis =
            |_: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
                PinBasis {
                    token_count: 100,
                    pin_keys: Vec::new(),
                }
            };
        const TEST_LIMIT: usize = 512;
        let chunk_payload = "a".repeat(160);
        let root_id = store
            .create_or_append(
                &json!({"messages": [{"role": "system", "content": &chunk_payload}]}),
                None,
                "s",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let child_id = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": &chunk_payload}]}),
                Some(&root_id),
                "s",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

        // Compute exact remaining budget for a single delta message so merged
        // bytes == TEST_LIMIT (while `prefix.total_bytes + delta_bytes` is
        // `TEST_LIMIT + 2` due to separate chunk framing).
        let base_combined = vec![
            json!({"role": "system", "content": &chunk_payload}),
            json!({"role": "user", "content": &chunk_payload}),
            json!({"role": "user", "content": ""}),
        ];
        let base_len = json_approx_bytes(&base_combined);
        let pad = TEST_LIMIT - base_len;
        let exact_fit_delta = "b".repeat(pad);
        let mut req_exact = json!({
            "continuation_id": &child_id,
            "messages": [{"role": "user", "content": exact_fit_delta}],
        });
        assert_eq!(
            store
                .expand_chat_request_measured_with_limit(&mut req_exact, "s", "", 1_002, TEST_LIMIT)
                .unwrap(),
            Some(100)
        );
        assert_eq!(req_exact["messages"].as_array().unwrap().len(), 3);

        // One byte past TEST_LIMIT must fail closed with 400.
        let over_by_one_delta = "b".repeat(pad + 1);
        let mut req_over = json!({
            "continuation_id": &child_id,
            "messages": [{"role": "user", "content": over_by_one_delta}],
        });
        let err = store
            .expand_chat_request_measured_with_limit(&mut req_over, "s", "", 1_003, TEST_LIMIT)
            .unwrap_err();
        assert_eq!(err.status, 400);

        // Delta alone exceeding TEST_LIMIT fails fast with 400 before flattening prefix.
        let huge_delta = "c".repeat(TEST_LIMIT);
        let mut req_huge = json!({
            "continuation_id": &child_id,
            "messages": [{"role": "user", "content": huge_delta}],
        });
        let err_huge = store
            .expand_chat_request_measured_with_limit(&mut req_huge, "s", "", 1_004, TEST_LIMIT)
            .unwrap_err();
        assert_eq!(err_huge.status, 400);
    }

    #[test]
    fn create_or_append_fails_404_when_parent_deleted_during_off_lock_basis() {
        let store = ContinuationStore::default();
        let basis =
            |_: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
                PinBasis {
                    token_count: 32,
                    pin_keys: Vec::new(),
                }
            };
        let parent_id = store
            .create_or_append(
                &json!({
                    "name": "ephemeral-parent",
                    "messages": [{"role": "system", "content": "parent-payload"}],
                    "tools": [{"type": "function", "function": {"name": "read"}}]
                }),
                None,
                "scope-race",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

        // Simulate concurrent deletion of the parent while off-lock tokenization runs.
        let err = store
            .create_or_append(
                &json!({"messages": [{"role": "user", "content": "child-delta"}]}),
                Some("ephemeral-parent"),
                "scope-race",
                "",
                1_001,
                |_, _, _, _, _| {
                    store.delete(&parent_id, "scope-race", 1_001).unwrap();
                    PinBasis {
                        token_count: 64,
                        pin_keys: Vec::new(),
                    }
                },
            )
            .unwrap_err();
        assert_eq!(err.status, 404);
        assert_eq!(store.stored_count(), 0);
        assert_eq!(store.stored_bytes(), 0);
    }

    #[test]
    fn scoped_alias_index_reclaims_empty_scopes_and_preserves_rebound_aliases() {
        let store = ContinuationStore::default();
        let basis =
            |_: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
                PinBasis::default()
            };

        let id1 = store
            .create_or_append(
                &json!({"name": "latest", "messages": [{"role": "user", "content": "v1"}]}),
                None,
                "tenant-a",
                "",
                1_000,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let id2 = store
            .create_or_append(
                &json!({"name": "latest", "messages": [{"role": "user", "content": "v2"}]}),
                None,
                "tenant-a",
                "",
                1_001,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_ne!(id1, id2);

        // Deleting v1 must NOT disturb the rebound alias pointing at v2.
        store.delete(&id1, "tenant-a", 1_002).unwrap();
        assert_eq!(
            store.get("latest", "tenant-a", 1_002).unwrap()["id"],
            json!(id2)
        );
        assert_eq!(
            store.get("latest", "tenant-b", 1_002).unwrap_err().status,
            404
        );

        // Deleting the final aliased record in tenant-a prunes the empty scope bucket.
        store.delete("latest", "tenant-a", 1_003).unwrap();
        assert!(store.lock().names.is_empty());
    }

    #[test]
    fn create_and_append_enforce_exact_tool_schema_bounds_and_pin_token_cap() {
        let store = ContinuationStore::default();
        let mut basis_calls = 0usize;

        // 1. Root create with inverted exact decimal tool bounds fails closed
        //    with `unsupported_schema` before basis computation or mutation.
        let bad_create_raw = br#"{"name":"bad-root","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}}]}"#;
        let bad_create_val: Value = serde_json::from_slice(bad_create_raw).unwrap();
        let err = store
            .create_or_append_with_raw(
                &bad_create_val,
                Some(bad_create_raw),
                None,
                "scope-schema",
                "",
                1_000,
                |_, _, _, _, _| {
                    basis_calls += 1;
                    PinBasis::default()
                },
            )
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.code, Some("unsupported_schema"));
        assert!(
            err.message.contains("#/properties/x/minimum"),
            "{}",
            err.message
        );
        assert_eq!(basis_calls, 0);
        assert_eq!(store.stored_count(), 0);

        // 2. Valid root create (zero-clone root delta borrow) + single-chunk
        //    empty-delta append (zero-clone parent delta borrow).
        let ok_root_raw = br#"{"name":"ok-root","messages":[{"role":"system","content":"be concise"},{"role":"user","content":"start"}]}"#;
        let ok_root_val: Value = serde_json::from_slice(ok_root_raw).unwrap();
        let root_meta = store
            .create_or_append_with_raw(
                &ok_root_val,
                Some(ok_root_raw),
                None,
                "scope-schema",
                "",
                1_001,
                |msgs, _, _, _, _| {
                    basis_calls += 1;
                    assert_eq!(msgs.len(), 2);
                    PinBasis {
                        token_count: 16,
                        pin_keys: Vec::new(),
                    }
                },
            )
            .unwrap();
        let root_id = root_meta["id"].as_str().unwrap().to_string();
        assert_eq!(basis_calls, 1);

        let empty_delta_raw = br#"{"name":"ok-root-aliased"}"#;
        let empty_delta_val: Value = serde_json::from_slice(empty_delta_raw).unwrap();
        let aliased = store
            .create_or_append_with_raw(
                &empty_delta_val,
                Some(empty_delta_raw),
                Some(&root_id),
                "scope-schema",
                "",
                1_002,
                |msgs, _, _, _, _| {
                    basis_calls += 1;
                    assert_eq!(msgs.len(), 2);
                    PinBasis {
                        token_count: 16,
                        pin_keys: Vec::new(),
                    }
                },
            )
            .unwrap();
        assert_eq!(aliased["message_count"], 2);
        assert_eq!(basis_calls, 2);

        // 3. Append overriding `tools` with inverted exact bounds fails closed.
        let bad_append_raw = br#"{"messages":[{"role":"user","content":"next"}],"tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}}]}"#;
        let bad_append_val: Value = serde_json::from_slice(bad_append_raw).unwrap();
        let append_err = store
            .create_or_append_with_raw(
                &bad_append_val,
                Some(bad_append_raw),
                Some(&root_id),
                "scope-schema",
                "",
                1_003,
                |_, _, _, _, _| {
                    basis_calls += 1;
                    PinBasis::default()
                },
            )
            .unwrap_err();
        assert_eq!(append_err.status, 400);
        assert_eq!(append_err.code, Some("unsupported_schema"));
        assert!(append_err.message.contains("#/properties/x/minimum"));
        assert_eq!(basis_calls, 2);
        assert_eq!(store.stored_count(), 2);

        // 4. Oversized `pin_token_ids` (> MAX_FORK_PIN_TOKENS) fails closed
        //    on create/append matching `/fork`.
        let too_many_pins = json!({
            "messages": [{"role": "user", "content": "pin"}],
            "pinned": true,
            "pin_token_ids": vec![1u32; fork::MAX_FORK_PIN_TOKENS + 1],
        });
        let pin_err = store
            .create_or_append_with_raw(
                &too_many_pins,
                None,
                None,
                "scope-schema",
                "",
                1_004,
                |_, _, _, _, _| {
                    basis_calls += 1;
                    PinBasis::default()
                },
            )
            .unwrap_err();
        assert_eq!(pin_err.status, 400);
        assert!(pin_err.message.contains("pin_token_ids length"));
        assert_eq!(basis_calls, 2);
    }
}
