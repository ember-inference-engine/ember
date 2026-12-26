//! Atomic N-way Copy-on-Write (CoW) continuation fork (`POST /v1/continuations/{id}/fork`).
//!
//! Creates up to [`MAX_FORK_BRANCHES`] independent child continuations from a
//! single resolved parent in one lockstep multi-rank CRUD transaction:
//! - Flattens the parent message chain **once** instead of `N` times.
//! - Shares the parent's `Arc<MessageNode>` and `Option<Arc<SharedTools>>`
//!   across every child branch with zero parent cloning and zero parent
//!   double-charging in `StoreInner::bytes`.
//! - Validates every branch and checks slot + byte budgets **atomically**
//!   before mutating any store state: an invalid branch or budget overflow
//!   leaves the store, LRU order, and allocation counters bit-for-bit untouched.
//! - Computes the exact same content-addressed `cont-<32hex>` ID, `PinBasis`,
//!   and `MessagePrefixCursor` as individual `POST /v1/continuations/{id}/append`
//!   calls so delta `/v1/chat/completions` turns and DP-EP prefix routing stay
//!   100% consistent across both routes.

use super::*;

/// Maximum child branches permitted in one atomic `/fork` transaction.
pub(crate) const MAX_FORK_BRANCHES: usize = 64;

/// Maximum explicit `pin_token_ids` entries accepted for a single forked branch
/// (`524,288` u32 tokens = `2 MiB`, bounded well below `MAX_EXPANDED_BYTES`).
pub(crate) const MAX_FORK_PIN_TOKENS: usize = 524_288;

/// Cumulative expanded prompt byte ceiling across branches in a single `/fork`
/// transaction that require full-parent template render & tokenization (e.g.
/// `pinned: true` or explicit `tools` overrides with non-empty deltas), keeping
/// lockstep cluster-wide continuation CRUD work strictly bounded.
pub(crate) const MAX_FORK_FULL_BASIS_WORK_BYTES: usize = MAX_EXPANDED_BYTES;

pub(super) fn validate_explicit_pin_token_count(
    len: usize,
    ctx: &str,
) -> Result<(), ProtocolError> {
    if len > MAX_FORK_PIN_TOKENS {
        return Err(ProtocolError::bad_request(format!(
            "{ctx}pin_token_ids length ({len}) exceeds maximum of {MAX_FORK_PIN_TOKENS} tokens"
        )));
    }
    Ok(())
}

struct ParsedForkBranch {
    name: Option<String>,
    pinned: bool,
    ttl_secs: Option<u64>,
    body_salt_raw: Option<String>,
    delta_messages: Vec<Value>,
    delta_bytes: usize,
    explicit_tools: Option<Vec<Value>>,
    explicit_tools_bytes: Option<usize>,
    explicit_pin_tokens: Option<Vec<u32>>,
}

struct PreparedForkBranch {
    id: String,
    name: Option<String>,
    pinned: bool,
    ttl_secs: Option<u64>,
    expires_at_ms: Option<u64>,
    merged_salt_raw: Option<String>,
    body_salt: Option<CacheSalt>,
    delta_messages: Vec<Value>,
    delta_bytes: usize,
    total_msg_len: usize,
    total_msg_bytes: usize,
    explicit_tools: Option<Vec<Value>>,
    explicit_tools_bytes: Option<usize>,
    basis: PinBasis,
    cursor: crate::world_proxy::json_scan::MessagePrefixCursor,
}

fn parse_optional_pinned(
    obj: &serde_json::Map<String, Value>,
    ctx: &str,
) -> Result<Option<bool>, ProtocolError> {
    match obj.get("pinned").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| ProtocolError::bad_request(format!("{ctx}pinned must be a boolean"))),
    }
}

fn parse_optional_ttl_secs(
    obj: &serde_json::Map<String, Value>,
    ctx: &str,
) -> Result<Option<u64>, ProtocolError> {
    match obj.get("ttl_secs").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v.as_u64().filter(|&n| n > 0).map(Some).ok_or_else(|| {
            ProtocolError::bad_request(format!("{ctx}ttl_secs must be a positive integer"))
        }),
    }
}

fn parse_optional_salt(
    val: &Value,
    obj: &serde_json::Map<String, Value>,
    ctx: &str,
) -> Result<Option<String>, ProtocolError> {
    let raw = match obj.get(CACHE_SALT_FIELD).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                ProtocolError::bad_request(format!("{ctx}cache_salt must be a string"))
            })?;
            (!s.is_empty()).then(|| s.to_string())
        }
    };
    let _ = parse_cache_salt_json(val).map_err(ProtocolError::bad_request)?;
    Ok(raw)
}

fn parse_fork_branches(body: &Value) -> Result<Vec<ParsedForkBranch>, ProtocolError> {
    let Some(obj) = body.as_object() else {
        return Err(ProtocolError::bad_request(
            "continuation fork body must be a JSON object",
        ));
    };
    let default_pinned = parse_optional_pinned(obj, "")?.unwrap_or(false);
    let default_ttl_secs = parse_optional_ttl_secs(obj, "")?;
    let default_salt_raw = parse_optional_salt(body, obj, "")?;

    let branches_arr = obj
        .get("branches")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| ProtocolError::bad_request("branches must be a non-empty array"))?;
    if branches_arr.len() > MAX_FORK_BRANCHES {
        return Err(ProtocolError::bad_request(format!(
            "branches exceeds maximum of {MAX_FORK_BRANCHES} per fork"
        )));
    }

    let mut seen_names = HashSet::with_capacity(branches_arr.len());
    let mut parsed = Vec::with_capacity(branches_arr.len());
    for (idx, branch_val) in branches_arr.iter().enumerate() {
        let ctx = format!("branches[{idx}].");
        let Some(bobj) = branch_val.as_object() else {
            return Err(ProtocolError::bad_request(format!(
                "branches[{idx}] must be a JSON object"
            )));
        };
        if bobj.get("parent_id").is_some_and(|v| !v.is_null()) {
            return Err(ProtocolError::bad_request(format!(
                "branches[{idx}] must not specify parent_id; parent is determined by the fork route"
            )));
        }
        let name: Option<String> = match bobj.get("name").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    ProtocolError::bad_request(format!("{ctx}name must be a string"))
                })?;
                if !valid_alias_name(s) {
                    return Err(ProtocolError::bad_request(format!(
                        "{ctx}name must be 1..=128 ASCII characters from [A-Za-z0-9_.:@-]"
                    )));
                }
                if !seen_names.insert(s.to_string()) {
                    return Err(ProtocolError::bad_request(format!(
                        "duplicate branch name {s:?} in fork request"
                    )));
                }
                Some(s.to_string())
            }
        };
        let pinned = parse_optional_pinned(bobj, &ctx)?.unwrap_or(default_pinned);
        let ttl_secs = parse_optional_ttl_secs(bobj, &ctx)?.or(default_ttl_secs);
        let body_salt_raw =
            parse_optional_salt(branch_val, bobj, &ctx)?.or_else(|| default_salt_raw.clone());

        let delta_messages: Vec<Value> = match bobj.get("messages").filter(|v| !v.is_null()) {
            None => Vec::new(),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| {
                    ProtocolError::bad_request(format!("{ctx}messages must be an array"))
                })?;
                if !arr.iter().all(Value::is_object) {
                    return Err(ProtocolError::bad_request(format!(
                        "each entry in {ctx}messages must be an object"
                    )));
                }
                arr.clone()
            }
        };
        let explicit_tools: Option<Vec<Value>> = match bobj.get("tools").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| {
                    ProtocolError::bad_request(format!("{ctx}tools must be an array"))
                })?;
                Some(arr.clone())
            }
        };
        let explicit_pin_tokens: Option<Vec<u32>> =
            match bobj.get("pin_token_ids").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| {
                        ProtocolError::bad_request(format!(
                            "{ctx}pin_token_ids must be an array of integers"
                        ))
                    })?;
                    validate_explicit_pin_token_count(arr.len(), &ctx)?;
                    let mut ids = Vec::with_capacity(arr.len());
                    for item in arr {
                        let id = item
                            .as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or_else(|| {
                                ProtocolError::bad_request(format!(
                                    "{ctx}pin_token_ids must contain unsigned 32-bit integers"
                                ))
                            })?;
                        ids.push(id);
                    }
                    Some(ids)
                }
            };
        let delta_bytes = json_approx_bytes(&delta_messages);
        let explicit_tools_bytes = explicit_tools.as_deref().map(json_approx_bytes);
        parsed.push(ParsedForkBranch {
            name,
            pinned,
            ttl_secs,
            body_salt_raw,
            delta_messages,
            delta_bytes,
            explicit_tools,
            explicit_tools_bytes,
            explicit_pin_tokens,
        });
    }
    Ok(parsed)
}

fn batch_additional_bytes(
    inner: &StoreInner,
    parent_node: &MessageNode,
    parent_tools: Option<&SharedTools>,
    prepared: &[PreparedForkBranch],
) -> usize {
    let mut added = 0usize;
    let mut seen_new_ids = HashSet::with_capacity(prepared.len());
    let mut any_new = false;
    let mut any_new_inherits_tools = false;
    for branch in prepared {
        if inner.records.contains_key(&branch.id) || !seen_new_ids.insert(branch.id.as_str()) {
            continue;
        }
        any_new = true;
        added = added.saturating_add(branch.delta_bytes);
        if let Some(tb) = branch.explicit_tools_bytes {
            added = added.saturating_add(tb);
        } else {
            any_new_inherits_tools = true;
        }
    }
    if !any_new {
        return 0;
    }
    let mut seen_chunks = HashSet::with_hasher(crate::serve::SlotBuildHasher::default());
    let mut cur = Some(parent_node);
    while let Some(node) = cur {
        if seen_chunks.insert(node.chunk_id) && !inner.chunk_refs.contains_key(&node.chunk_id) {
            added = added.saturating_add(node.delta_bytes);
        }
        cur = node.parent.as_deref();
    }
    if any_new_inherits_tools {
        if let Some(t) = parent_tools {
            if !inner.tools_refs.contains_key(&t.tools_id) {
                added = added.saturating_add(t.bytes);
            }
        }
    }
    added
}

fn batch_min_required_bytes(
    inner: &StoreInner,
    resolved_parent_id: &str,
    batch_ids: &HashSet<&str>,
    parent_node: &MessageNode,
    parent_tools: Option<&SharedTools>,
    prepared: &[PreparedForkBranch],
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
    for rec in inner
        .records
        .values()
        .filter(|r| r.pinned || r.id == resolved_parent_id || batch_ids.contains(r.id.as_str()))
    {
        charge_chain(&rec.messages, rec.tools.as_deref());
    }

    let mut seen_new_ids = HashSet::with_capacity(prepared.len());
    let mut new_branch_bytes = 0usize;
    let mut any_new = false;
    let mut any_new_inherits_tools = false;
    for branch in prepared {
        if inner.records.contains_key(&branch.id) || !seen_new_ids.insert(branch.id.as_str()) {
            continue;
        }
        any_new = true;
        new_branch_bytes = new_branch_bytes.saturating_add(branch.delta_bytes);
        if let Some(tb) = branch.explicit_tools_bytes {
            new_branch_bytes = new_branch_bytes.saturating_add(tb);
        } else {
            any_new_inherits_tools = true;
        }
    }
    if any_new {
        charge_chain(
            parent_node,
            if any_new_inherits_tools {
                parent_tools
            } else {
                None
            },
        );
    }
    total.saturating_add(new_branch_bytes)
}

impl ContinuationStore {
    /// Atomically fork `1..=MAX_FORK_BRANCHES` Copy-on-Write child branches
    /// from `parent_key` (`POST /v1/continuations/{parent}/fork`).
    #[cfg(test)]
    pub(crate) fn fork_batch<F>(
        &self,
        parent_key: &str,
        body: &Value,
        scope: &str,
        headers: &str,
        now_ms: u64,
        compute_basis: F,
    ) -> Result<Value, ProtocolError>
    where
        F: FnMut(&[Value], Option<&[Value]>, Option<CacheSalt>, bool, Option<&[u32]>) -> PinBasis,
    {
        self.fork_batch_with_raw(
            parent_key,
            body,
            None,
            scope,
            headers,
            now_ms,
            compute_basis,
        )
    }

    /// Variant of [`Self::fork_batch`] accepting the raw HTTP JSON body bytes so
    /// branch `tools` schemas are validated for exact decimal numeric bounds
    /// before mutating store state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fork_batch_with_raw<F>(
        &self,
        parent_key: &str,
        body: &Value,
        raw_body: Option<&[u8]>,
        scope: &str,
        headers: &str,
        now_ms: u64,
        mut compute_basis: F,
    ) -> Result<Value, ProtocolError>
    where
        F: FnMut(&[Value], Option<&[Value]>, Option<CacheSalt>, bool, Option<&[u32]>) -> PinBasis,
    {
        let parsed_branches = parse_fork_branches(body)?;
        if let Some(raw) = raw_body {
            if parsed_branches.iter().any(|b| b.explicit_tools.is_some()) {
                ember_core::grammar_schema::validate_raw_continuation_fork_schema_bounds(body, raw)
                    .map_err(|refusal| unsupported_schema_protocol_error(&refusal))?;
            }
        }

        // Phase 2: Resolve the parent once under a brief lock.
        let (
            resolved_parent_id,
            parent_node,
            parent_tools,
            parent_salt_raw,
            parent_cursor,
            parent_token_count,
            parent_pin_keys,
        ) = {
            let mut inner = self.lock();
            if inner.purge_expired(now_ms) {
                inner.rebuild_pinned_anchors();
                self.has_pins
                    .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                self.publish_anchors(&inner);
            }
            let parent = inner
                .resolve_scoped(parent_key, scope, now_ms)
                .ok_or_else(|| {
                    ProtocolError::not_found(format!("continuation {parent_key:?} not found"))
                })?;
            (
                parent.id.clone(),
                Arc::clone(&parent.messages),
                parent.tools.clone(),
                parent.cache_salt_raw.clone(),
                parent.routing.cursor.clone(),
                parent.token_count,
                parent.pin_keys.clone(),
            )
        };

        // Pre-validate every branch's expanded message count, byte budget, and
        // cumulative full-parent tokenization work before doing any expensive
        // flattening or tokenization.
        let header_salt = parse_cache_salt_header(headers);
        let parent_body_salt = parent_salt_raw.as_deref().and_then(CacheSalt::from_raw);
        let parent_effective_salt = CacheSalt::combine(header_salt, parent_body_salt);
        let mut max_delta_len = 0usize;
        let mut cumulative_full_basis_bytes = 0usize;
        for (idx, branch) in parsed_branches.iter().enumerate() {
            let total_msg_len = parent_node
                .len()
                .saturating_add(branch.delta_messages.len());
            if total_msg_len > MAX_EXPANDED_MESSAGES {
                return Err(ProtocolError::bad_request(format!(
                    "branches[{idx}] exceeds maximum of {MAX_EXPANDED_MESSAGES} messages"
                )));
            }
            let total_msg_bytes = parent_node.total_bytes.saturating_add(branch.delta_bytes);
            let tools_bytes = branch
                .explicit_tools_bytes
                .or_else(|| parent_tools.as_ref().map(|t| t.bytes))
                .unwrap_or(0);
            let pin_tokens_bytes = branch.explicit_pin_tokens.as_deref().map_or(0, |ids| {
                ids.len().saturating_mul(std::mem::size_of::<u32>())
            });
            let expanded_bytes = total_msg_bytes
                .saturating_add(tools_bytes)
                .saturating_add(pin_tokens_bytes);
            if expanded_bytes > MAX_EXPANDED_BYTES {
                return Err(ProtocolError::bad_request(format!(
                    "branches[{idx}] size ({expanded_bytes} bytes) exceeds {MAX_EXPANDED_BYTES}-byte limit"
                )));
            }
            let merged_salt_raw = branch
                .body_salt_raw
                .as_deref()
                .or(parent_salt_raw.as_deref());
            let body_salt = merged_salt_raw.and_then(CacheSalt::from_raw);
            let effective_salt = CacheSalt::combine(header_salt, body_salt);
            let can_reuse_parent_basis = branch.delta_messages.is_empty()
                && branch.explicit_tools.is_none()
                && branch.explicit_pin_tokens.is_none()
                && (!branch.pinned
                    || (effective_salt == parent_effective_salt && !parent_pin_keys.is_empty()));
            let can_use_delta_only_basis = !branch.pinned
                && branch.explicit_tools.is_none()
                && branch.explicit_pin_tokens.is_none();
            if !can_reuse_parent_basis
                && !can_use_delta_only_basis
                && branch.explicit_pin_tokens.is_none()
            {
                cumulative_full_basis_bytes = cumulative_full_basis_bytes
                    .saturating_add(total_msg_bytes.saturating_add(tools_bytes));
                if cumulative_full_basis_bytes > MAX_FORK_FULL_BASIS_WORK_BYTES {
                    return Err(ProtocolError::bad_request(format!(
                        "fork batch full-prompt tokenization budget ({cumulative_full_basis_bytes} bytes) \
                         exceeds {MAX_FORK_FULL_BASIS_WORK_BYTES}-byte limit; fork unpinned branches or \
                         split pinned/custom-tool forks into smaller batches"
                    )));
                }
            }
            max_delta_len = max_delta_len.max(branch.delta_messages.len());
        }

        // Phase 3: Flatten the shared parent ONCE and compute every child's
        // deterministic ID, pin basis (reusing parent basis or delta-only
        // tokenization for unpinned branches), and incremental routing cursor
        // off-lock.
        let mut merged_messages =
            Vec::with_capacity(parent_node.len().saturating_add(max_delta_len));
        parent_node.flatten_into(&mut merged_messages);
        let parent_len = merged_messages.len();

        let mut seen_branch_ids = HashSet::with_capacity(parsed_branches.len());
        let mut prepared = Vec::with_capacity(parsed_branches.len());
        let mut metas = Vec::with_capacity(parsed_branches.len());
        for branch in parsed_branches {
            merged_messages.truncate(parent_len);
            merged_messages.extend(branch.delta_messages.iter().cloned());

            let merged_salt_raw = branch.body_salt_raw.or_else(|| parent_salt_raw.clone());
            let body_salt = merged_salt_raw.as_deref().and_then(CacheSalt::from_raw);
            let effective_salt = CacheSalt::combine(header_salt, body_salt);
            let tools_slice: Option<&[Value]> = branch
                .explicit_tools
                .as_deref()
                .or_else(|| parent_tools.as_deref().map(|t| t.values.as_ref()));

            let id = continuation_id(
                scope,
                Some(&resolved_parent_id),
                branch.name.as_deref(),
                &merged_messages,
                tools_slice,
                merged_salt_raw.as_deref(),
            );
            if id == resolved_parent_id || !seen_branch_ids.insert(id.clone()) {
                return Err(ProtocolError::bad_request(format!(
                    "duplicate branch content (id {id:?}) in fork request"
                )));
            }

            let basis = if branch.delta_messages.is_empty()
                && branch.explicit_tools.is_none()
                && branch.explicit_pin_tokens.is_none()
            {
                if !branch.pinned {
                    PinBasis {
                        token_count: parent_token_count,
                        pin_keys: Vec::new(),
                    }
                } else if effective_salt == parent_effective_salt && !parent_pin_keys.is_empty() {
                    PinBasis {
                        token_count: parent_token_count,
                        pin_keys: parent_pin_keys.clone(),
                    }
                } else {
                    compute_basis(&merged_messages, tools_slice, effective_salt, true, None)
                }
            } else if !branch.pinned
                && branch.explicit_tools.is_none()
                && branch.explicit_pin_tokens.is_none()
            {
                // Unpinned branches inheriting parent tools never produce
                // cryptographic pin keys; tokenize ONLY the delta slice instead
                // of re-rendering a 100k-token parent up to 64x under the
                // cluster-wide continuation CRUD lock.
                let delta_basis =
                    compute_basis(&branch.delta_messages, None, effective_salt, false, None);
                PinBasis {
                    token_count: parent_token_count.saturating_add(delta_basis.token_count),
                    pin_keys: Vec::new(),
                }
            } else {
                compute_basis(
                    &merged_messages,
                    tools_slice,
                    effective_salt,
                    branch.pinned,
                    branch.explicit_pin_tokens.as_deref(),
                )
            };
            let cursor = if branch.delta_messages.is_empty() {
                parent_cursor.clone()
            } else {
                let fallback = json!({ "messages": &branch.delta_messages });
                serde_json::to_vec(&fallback)
                    .ok()
                    .and_then(|buf| {
                        crate::world_proxy::json_scan::extend_continuation_cursor(
                            Some(&parent_cursor),
                            &buf,
                        )
                    })
                    .unwrap_or_else(|| parent_cursor.clone())
            };
            let total_msg_len = parent_len.saturating_add(branch.delta_messages.len());
            let total_msg_bytes = parent_node.total_bytes.saturating_add(branch.delta_bytes);
            let expires_at_ms = branch
                .ttl_secs
                .map(|s| now_ms.saturating_add(s.saturating_mul(1_000)));
            let meta = json!({
                "object": "continuation",
                "id": id,
                "name": branch.name,
                "parent_id": resolved_parent_id,
                "message_count": total_msg_len,
                "token_count": basis.token_count,
                "has_tools": branch.explicit_tools.is_some() || parent_tools.is_some(),
                "pinned": branch.pinned,
                "ttl_secs": branch.ttl_secs,
            });
            metas.push(meta);
            prepared.push(PreparedForkBranch {
                id,
                name: branch.name,
                pinned: branch.pinned,
                ttl_secs: branch.ttl_secs,
                expires_at_ms,
                merged_salt_raw,
                body_salt,
                delta_messages: branch.delta_messages,
                delta_bytes: branch.delta_bytes,
                total_msg_len,
                total_msg_bytes,
                explicit_tools: branch.explicit_tools,
                explicit_tools_bytes: branch.explicit_tools_bytes,
                basis,
                cursor,
            });
        }
        drop(merged_messages);

        // Phase 4: Single-lock atomic parent re-verification, capacity check,
        // parent-preserving eviction, and all-or-nothing commit sharing the
        // parent's Arc<MessageNode>.
        let mut inner = self.lock();
        let purged = inner.purge_expired(now_ms);
        let parent_still_valid = inner
            .records
            .get(&resolved_parent_id)
            .is_some_and(|r| r.scope == scope && !r.is_expired(now_ms));
        if !parent_still_valid {
            if purged {
                inner.rebuild_pinned_anchors();
                self.has_pins
                    .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                self.publish_anchors(&inner);
            }
            return Err(ProtocolError::not_found(format!(
                "continuation {parent_key:?} not found"
            )));
        }

        let batch_ids: HashSet<&str> = prepared.iter().map(|b| b.id.as_str()).collect();
        let new_slot_count = batch_ids
            .iter()
            .filter(|&&id| !inner.records.contains_key(id))
            .count();
        let add_bytes =
            batch_additional_bytes(&inner, &parent_node, parent_tools.as_deref(), &prepared);
        let needs_eviction = inner.records.len().saturating_add(new_slot_count)
            > inner.max_continuations
            || inner.bytes.saturating_add(add_bytes) > inner.max_bytes;

        if needs_eviction {
            let kept_existing = inner
                .records
                .values()
                .filter(|r| {
                    r.pinned || r.id == resolved_parent_id || batch_ids.contains(r.id.as_str())
                })
                .count();
            let required_slots = kept_existing.saturating_add(new_slot_count);
            let min_bytes = batch_min_required_bytes(
                &inner,
                &resolved_parent_id,
                &batch_ids,
                &parent_node,
                parent_tools.as_deref(),
                &prepared,
            );
            if required_slots > inner.max_continuations || min_bytes > inner.max_bytes {
                if purged {
                    inner.rebuild_pinned_anchors();
                    self.has_pins
                        .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
                    self.publish_anchors(&inner);
                }
                self.budget_rejects.fetch_add(1, Ordering::Relaxed);
                if required_slots > inner.max_continuations {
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

        // Touch the shared parent once before eviction so the trunk stays hot
        // identically across every DP-EP/TP rank.
        let seq = inner.next_crud_seq();
        if let Some(parent) = inner.records.get_mut(&resolved_parent_id) {
            parent.last_crud_seq = seq;
        }

        if needs_eviction {
            let mut victims: Vec<(u64, String)> = inner
                .records
                .values()
                .filter(|r| {
                    !r.pinned && r.id != resolved_parent_id && !batch_ids.contains(r.id.as_str())
                })
                .map(|r| (r.last_crud_seq, r.id.clone()))
                .collect();
            victims.sort_unstable();
            let mut evicted = 0u64;
            for (_, victim_id) in victims {
                let current_add = batch_additional_bytes(
                    &inner,
                    &parent_node,
                    parent_tools.as_deref(),
                    &prepared,
                );
                if inner.records.len().saturating_add(new_slot_count) <= inner.max_continuations
                    && inner.bytes.saturating_add(current_add) <= inner.max_bytes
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

        for branch in prepared {
            if inner.records.contains_key(&branch.id) {
                let seq = inner.next_crud_seq();
                let routing_id = inner.next_alloc_id();
                let routing = Arc::new(ContinuationRouting {
                    routing_id,
                    cursor: branch.cursor,
                    body_salt: branch.body_salt,
                    token_count: branch.basis.token_count,
                });
                if let Some(existing) = inner.records.get_mut(&branch.id) {
                    existing.pinned = branch.pinned;
                    existing.pin_keys = branch.basis.pin_keys;
                    existing.token_count = branch.basis.token_count;
                    existing.ttl_secs = branch.ttl_secs;
                    existing.expires_at_ms = branch.expires_at_ms;
                    existing.last_crud_seq = seq;
                    existing.routing = routing;
                }
                if let Some(alias) = branch.name {
                    inner.insert_alias(scope, alias, branch.id);
                }
                continue;
            }

            let chunk_id = inner.next_alloc_id();
            let routing = Arc::new(ContinuationRouting {
                routing_id: chunk_id,
                cursor: branch.cursor,
                body_salt: branch.body_salt,
                token_count: branch.basis.token_count,
            });
            let messages = Arc::new(MessageNode {
                chunk_id,
                parent: Some(Arc::clone(&parent_node)),
                delta: Arc::from(branch.delta_messages),
                total_len: branch.total_msg_len,
                delta_bytes: branch.delta_bytes,
                total_bytes: branch.total_msg_bytes,
            });
            let tools = match branch.explicit_tools {
                Some(t) => {
                    let tools_id = inner.next_alloc_id();
                    Some(Arc::new(SharedTools {
                        tools_id,
                        values: Arc::from(t),
                        bytes: branch.explicit_tools_bytes.unwrap_or(0),
                    }))
                }
                None => parent_tools.clone(),
            };
            let seq = inner.next_crud_seq();
            let record = ContinuationRecord {
                id: branch.id,
                name: branch.name,
                parent_id: Some(resolved_parent_id.clone()),
                scope: scope.to_string(),
                messages,
                tools,
                cache_salt_raw: branch.merged_salt_raw,
                pinned: branch.pinned,
                pin_keys: branch.basis.pin_keys,
                token_count: branch.basis.token_count,
                ttl_secs: branch.ttl_secs,
                expires_at_ms: branch.expires_at_ms,
                last_crud_seq: seq,
                routing,
            };
            inner.insert_record(record);
        }

        inner.rebuild_pinned_anchors();
        self.has_pins
            .store(!inner.pinned_anchors.is_empty(), Ordering::Relaxed);
        self.publish_anchors(&inner);
        Ok(json!({
            "object": "continuation.fork",
            "parent_id": resolved_parent_id,
            "branches": metas,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::{pooled_hit_serving, response_body, run_handle_request_raw};

    fn fake_basis(
        msgs: &[Value],
        _tools: Option<&[Value]>,
        _salt: Option<CacheSalt>,
        pin: bool,
        _explicit: Option<&[u32]>,
    ) -> PinBasis {
        let len = msgs.len();
        PinBasis {
            token_count: len * 32,
            pin_keys: if pin {
                vec![([len as u8; 32], [len as u8; 16])]
            } else {
                Vec::new()
            },
        }
    }

    #[test]
    fn cow_fork_shares_parent_arc_charges_parent_once_and_matches_append_ids() {
        let store = ContinuationStore::default();
        let big_system = "repo-context ".repeat(2_000);
        let root_body = json!({
            "name": "repo-root",
            "messages": [{"role": "system", "content": big_system}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
            "cache_salt": "team-cow",
            "pinned": true,
        });
        let root = store
            .create_or_append(&root_body, None, "scope-a", "", 1_000, fake_basis)
            .unwrap();
        let root_id = root["id"].as_str().unwrap().to_string();
        let root_bytes = store.stored_bytes();
        assert!(root_bytes > 20_000);

        let delta_a = json!({"role": "user", "content": "hypothesis alpha"});
        let delta_b = json!({"role": "user", "content": "hypothesis beta"});
        let delta_c = json!({"role": "user", "content": "hypothesis gamma"});
        let fork_body = json!({
            "ttl_secs": 600,
            "branches": [
                {"name": "hyp-a", "messages": [delta_a]},
                {"name": "hyp-b", "messages": [delta_b], "pinned": true},
                {"name": "hyp-c", "messages": [delta_c], "cache_salt": "custom-c"},
                {"name": "hyp-empty"}
            ]
        });
        let forked = store
            .fork_batch("repo-root", &fork_body, "scope-a", "", 1_000, fake_basis)
            .unwrap();
        assert_eq!(forked["object"], "continuation.fork");
        assert_eq!(forked["parent_id"], root_id);
        let branches = forked["branches"].as_array().unwrap();
        assert_eq!(branches.len(), 4);
        assert_eq!(store.stored_count(), 5);

        // CoW byte proof: 4 branches add ONLY their tiny deltas (<< 1 KiB),
        // never re-charging the 26 KiB parent message or shared tool menu.
        let added_bytes = store.stored_bytes().saturating_sub(root_bytes);
        assert!(
            added_bytes < 512,
            "expected tiny CoW delta bytes, got {added_bytes} (root={root_bytes})"
        );

        // Verify Arc pointer sharing of parent MessageNode and SharedTools.
        {
            let inner = store.lock();
            let parent_rec = inner.records.get(&root_id).unwrap();
            for b in branches {
                let bid = b["id"].as_str().unwrap();
                let child_rec = inner.records.get(bid).unwrap();
                assert!(Arc::ptr_eq(
                    child_rec.messages.parent.as_ref().unwrap(),
                    &parent_rec.messages
                ));
                assert!(Arc::ptr_eq(
                    child_rec.tools.as_ref().unwrap(),
                    parent_rec.tools.as_ref().unwrap()
                ));
            }
        }

        // Cross-route equivalence: sequential `/append` on a fresh store yields
        // the exact same content-addressed IDs and routing cursors.
        let append_store = ContinuationStore::default();
        append_store
            .create_or_append(&root_body, None, "scope-a", "", 1_000, fake_basis)
            .unwrap();
        let single_a = append_store
            .create_or_append(
                &json!({"name": "hyp-a", "messages": [{"role": "user", "content": "hypothesis alpha"}], "ttl_secs": 600}),
                Some("repo-root"),
                "scope-a",
                "",
                1_000,
                fake_basis,
            )
            .unwrap();
        assert_eq!(branches[0]["id"], single_a["id"]);
        assert_eq!(branches[0]["token_count"], single_a["token_count"]);
        assert_eq!(branches[0]["ttl_secs"], 600);
        assert_eq!(branches[1]["pinned"], true);
        assert_eq!(branches[3]["message_count"], 1);

        // Delta expansion works seamlessly on every forked branch.
        let mut req = json!({
            "continuation_id": "hyp-c",
            "messages": [{"role": "user", "content": "follow-up"}]
        });
        assert!(store
            .expand_chat_request(&mut req, "scope-a", "", 1_050)
            .unwrap());
        assert_eq!(req["messages"].as_array().unwrap().len(), 3);
        assert_eq!(req["messages"][1]["content"], "hypothesis gamma");
        assert_eq!(req["messages"][2]["content"], "follow-up");
        assert_eq!(req["cache_salt"], "custom-c");
        assert_eq!(req["tools"][0]["function"]["name"], "read_file");
    }

    #[test]
    fn fork_is_atomic_on_validation_error_and_budget_exhaustion() {
        let store = ContinuationStore::with_limits(None, 3, 4_096);
        let root = store
            .create_or_append(
                &json!({
                    "name": "trunk",
                    "messages": [{"role": "system", "content": "root"}],
                    "pinned": true,
                }),
                None,
                "scope-b",
                "",
                100,
                fake_basis,
            )
            .unwrap();
        let root_id = root["id"].as_str().unwrap().to_string();
        let bytes_before = store.stored_bytes();

        // 1. Validation failure on branch #2 must not commit branch #1.
        let bad = store.fork_batch(
            &root_id,
            &json!({
                "branches": [
                    {"name": "ok-1", "messages": [{"role": "user", "content": "a"}]},
                    {"name": "bad/slash", "messages": [{"role": "user", "content": "b"}]}
                ]
            }),
            "scope-b",
            "",
            100,
            fake_basis,
        );
        assert_eq!(bad.unwrap_err().status, 400);
        assert_eq!(store.stored_count(), 1);
        assert_eq!(store.stored_bytes(), bytes_before);

        // 2. Duplicate alias within one fork fails closed with zero mutation.
        let dup = store.fork_batch(
            &root_id,
            &json!({
                "branches": [
                    {"name": "same", "messages": [{"role": "user", "content": "a"}]},
                    {"name": "same", "messages": [{"role": "user", "content": "b"}]}
                ]
            }),
            "scope-b",
            "",
            100,
            fake_basis,
        );
        assert_eq!(dup.unwrap_err().status, 400);
        assert_eq!(store.stored_count(), 1);

        // 3. Cross-scope parent lookup returns 404.
        let wrong_scope = store.fork_batch(
            &root_id,
            &json!({"branches": [{"messages": [{"role": "user", "content": "a"}]}]}),
            "other-scope",
            "",
            100,
            fake_basis,
        );
        assert_eq!(wrong_scope.unwrap_err().status, 404);

        // 4. Slot-budget exhaustion (1 pinned trunk + 3 new branches > limit 3)
        //    fails closed atomically with ZERO partial commits and increments budget_rejects.
        let full = store.fork_batch(
            &root_id,
            &json!({
                "branches": [
                    {"name": "b1", "messages": [{"role": "user", "content": "1"}]},
                    {"name": "b2", "messages": [{"role": "user", "content": "2"}]},
                    {"name": "b3", "messages": [{"role": "user", "content": "3"}]}
                ]
            }),
            "scope-b",
            "",
            100,
            fake_basis,
        );
        assert_eq!(full.unwrap_err().status, 400);
        assert_eq!(store.stored_count(), 1);
        assert_eq!(store.budget_rejects_handle().load(Ordering::Relaxed), 1);

        // 5. Fitting 2 branches into remaining 2 slots succeeds atomically!
        let ok = store
            .fork_batch(
                &root_id,
                &json!({
                    "branches": [
                        {"name": "b1", "messages": [{"role": "user", "content": "1"}]},
                        {"name": "b2", "messages": [{"role": "user", "content": "2"}]}
                    ]
                }),
                "scope-b",
                "",
                100,
                fake_basis,
            )
            .unwrap();
        assert_eq!(ok["branches"].as_array().unwrap().len(), 2);
        assert_eq!(store.stored_count(), 3);
    }

    #[test]
    fn http_fork_route_creates_branches_and_enforces_post_only() {
        let mut serving = pooled_hit_serving(16, 16);
        let create = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name": "swarm-trunk",
                "messages": [{"role": "user", "content": "shared trunk"}],
                "pinned": true,
            }))
            .unwrap(),
            "",
        );
        assert!(create.starts_with("HTTP/1.1 201 Created\r\n"), "{create}");

        let fork = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations/swarm-trunk/fork",
            serde_json::to_vec(&json!({
                "branches": [
                    {"name": "arm-1", "messages": [{"role": "user", "content": "plan one"}]},
                    {"name": "arm-2", "messages": [{"role": "user", "content": "plan two"}]}
                ]
            }))
            .unwrap(),
            "",
        );
        assert!(fork.starts_with("HTTP/1.1 201 Created\r\n"), "{fork}");
        let body = response_body(&fork);
        assert_eq!(body["object"], "continuation.fork");
        assert_eq!(body["branches"].as_array().unwrap().len(), 2);
        assert_eq!(body["branches"][0]["name"], "arm-1");
        assert_eq!(body["branches"][1]["name"], "arm-2");

        let inspect = run_handle_request_raw(
            &mut serving,
            "GET",
            "/v1/continuations/arm-2",
            Vec::new(),
            "",
        );
        assert!(inspect.starts_with("HTTP/1.1 200 OK\r\n"), "{inspect}");
        assert_eq!(response_body(&inspect)["message_count"], 2);

        let wrong_method = run_handle_request_raw(
            &mut serving,
            "GET",
            "/v1/continuations/swarm-trunk/fork",
            Vec::new(),
            "",
        );
        assert!(
            wrong_method.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "{wrong_method}"
        );
        assert!(
            wrong_method.contains("Allow: POST\r\n"),
            "missing Allow: POST header: {wrong_method}"
        );
    }

    #[test]
    fn fork_returns_404_when_parent_deleted_between_phase2_and_phase4() {
        let store = ContinuationStore::default();
        let root = store
            .create_or_append(
                &json!({
                    "name": "ephemeral-trunk",
                    "messages": [{"role": "system", "content": "shared"}],
                    "pinned": true,
                }),
                None,
                "scope-toctou",
                "",
                1_000,
                fake_basis,
            )
            .unwrap();
        let root_id = root["id"].as_str().unwrap().to_string();

        // Simulate concurrent deletion of the parent while Phase 3 runs off-lock.
        let mut deleted = false;
        let err = store
            .fork_batch(
                &root_id,
                &json!({
                    "branches": [
                        {"name": "child-1", "messages": [{"role": "user", "content": "a"}]},
                        {"name": "child-2", "messages": [{"role": "user", "content": "b"}]}
                    ]
                }),
                "scope-toctou",
                "",
                1_000,
                |msgs, tools, salt, pin, explicit| {
                    if !deleted {
                        deleted = true;
                        assert!(store.delete(&root_id, "scope-toctou", 1_000).is_ok());
                    }
                    fake_basis(msgs, tools, salt, pin, explicit)
                },
            )
            .unwrap_err();
        assert_eq!(err.status, 404);
        assert_eq!(
            store.stored_count(),
            0,
            "TOCTOU parent deletion must commit zero orphan child continuations"
        );
    }

    #[test]
    fn fork_never_evicts_unpinned_parent_trunk_under_slot_or_byte_pressure() {
        // Store limit = 2 slots: unpinned parent + 1 bystander.
        let store = ContinuationStore::with_limits(None, 2, 16_384);
        store
            .create_or_append(
                &json!({"name": "bystander", "messages": [{"role": "user", "content": "old"}]}),
                None,
                "scope-evict",
                "",
                100,
                fake_basis,
            )
            .unwrap();
        let trunk = store
            .create_or_append(
                &json!({"name": "unpinned-trunk", "messages": [{"role": "system", "content": "keep-me"}]}),
                None,
                "scope-evict",
                "",
                101,
                fake_basis,
            )
            .unwrap();
        let trunk_id = trunk["id"].as_str().unwrap().to_string();

        // Forking 2 children when limit is 2 would require evicting the unpinned
        // parent trunk -> MUST fail closed with 400 and leave parent intact!
        let too_many = store
            .fork_batch(
                &trunk_id,
                &json!({
                    "branches": [
                        {"name": "c1", "messages": [{"role": "user", "content": "1"}]},
                        {"name": "c2", "messages": [{"role": "user", "content": "2"}]}
                    ]
                }),
                "scope-evict",
                "",
                102,
                fake_basis,
            )
            .unwrap_err();
        assert_eq!(too_many.status, 400);
        assert!(store.get(&trunk_id, "scope-evict", 102).is_ok());

        // Forking 1 child evicts ONLY `bystander` while preserving unpinned `trunk`.
        let ok = store
            .fork_batch(
                &trunk_id,
                &json!({
                    "branches": [
                        {"name": "c1", "messages": [{"role": "user", "content": "1"}]}
                    ]
                }),
                "scope-evict",
                "",
                103,
                fake_basis,
            )
            .unwrap();
        assert_eq!(ok["parent_id"], trunk_id);
        assert_eq!(store.stored_count(), 2);
        assert!(
            store.get(&trunk_id, "scope-evict", 103).is_ok(),
            "parent trunk must remain retrievable after its own /fork"
        );
        assert!(store.get("bystander", "scope-evict", 103).is_err());
    }

    #[test]
    fn fork_reuses_parent_basis_and_avoids_full_parent_retokenization_for_unpinned_branches() {
        let store = ContinuationStore::default();
        let parent_msgs = json!([
            {"role": "system", "content": "m1"},
            {"role": "user", "content": "m2"},
            {"role": "assistant", "content": "m3"},
            {"role": "user", "content": "m4"},
            {"role": "assistant", "content": "m5"},
        ]);
        let trunk = store
            .create_or_append(
                &json!({"name": "big-trunk", "messages": parent_msgs, "pinned": true}),
                None,
                "scope-perf",
                "",
                1_000,
                fake_basis,
            )
            .unwrap();
        let trunk_id = trunk["id"].as_str().unwrap().to_string();

        let mut calls = 0usize;
        let mut max_msgs_tokenized = 0usize;
        let forked = store
            .fork_batch(
                &trunk_id,
                &json!({
                    "branches": [
                        {"name": "empty-unpinned"},
                        {"name": "empty-pinned", "pinned": true},
                        {"name": "delta-1", "messages": [{"role": "user", "content": "d1"}]},
                        {"name": "delta-2", "messages": [{"role": "user", "content": "d2"}]},
                        {"name": "delta-3", "messages": [{"role": "user", "content": "d3"}]}
                    ]
                }),
                "scope-perf",
                "",
                1_000,
                |msgs, tools, salt, pin, explicit| {
                    calls += 1;
                    max_msgs_tokenized = max_msgs_tokenized.max(msgs.len());
                    fake_basis(msgs, tools, salt, pin, explicit)
                },
            )
            .unwrap();

        // Empty-delta unpinned + empty-delta same-salt pinned reuse parent basis directly (0 calls).
        // All 3 unpinned delta branches tokenize ONLY their 1-message delta, NEVER the 5-message parent!
        assert_eq!(calls, 3);
        assert_eq!(max_msgs_tokenized, 1);
        let branches = forked["branches"].as_array().unwrap();
        assert_eq!(branches[0]["token_count"], 5 * 32);
        assert_eq!(branches[1]["token_count"], 5 * 32);
        assert_eq!(branches[2]["token_count"], 6 * 32);
    }

    #[test]
    fn fork_rejects_duplicate_computed_branch_ids_and_oversized_pin_token_ids() {
        let store = ContinuationStore::default();
        let trunk = store
            .create_or_append(
                &json!({"name": "dup-trunk", "messages": [{"role": "system", "content": "root"}]}),
                None,
                "scope-dup",
                "",
                500,
                fake_basis,
            )
            .unwrap();
        let trunk_id = trunk["id"].as_str().unwrap().to_string();

        // Two unnamed branches with identical messages & differing metadata hash
        // to the exact same `branch.id` -> must be rejected atomically with 400!
        let dup_err = store
            .fork_batch(
                &trunk_id,
                &json!({
                    "branches": [
                        {"messages": [{"role": "user", "content": "identical"}], "pinned": true, "ttl_secs": 300},
                        {"messages": [{"role": "user", "content": "identical"}], "pinned": false, "ttl_secs": 60}
                    ]
                }),
                "scope-dup",
                "",
                500,
                fake_basis,
            )
            .unwrap_err();
        assert_eq!(dup_err.status, 400);
        assert_eq!(store.stored_count(), 1);

        // Explicit pin_token_ids length cap fails closed cleanly.
        assert!(validate_explicit_pin_token_count(MAX_FORK_PIN_TOKENS, "branches[0].").is_ok());
        let cap_err =
            validate_explicit_pin_token_count(MAX_FORK_PIN_TOKENS + 1, "branches[0].").unwrap_err();
        assert_eq!(cap_err.status, 400);
    }

    #[test]
    fn http_create_append_and_fork_reject_inverted_exact_tool_bounds_atomically() {
        let mut serving = pooled_hit_serving(16, 16);

        // 1. POST /v1/continuations with inverted exact bounds -> 400 unsupported_schema.
        let bad_tools = r#"[{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}}]"#;
        let bad_create = format!(
            r#"{{"name":"bad-trunk","messages":[{{"role":"user","content":"hi"}}],"tools":{bad_tools}}}"#
        );
        let resp_create = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations",
            bad_create.into_bytes(),
            "",
        );
        assert!(
            resp_create.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "{resp_create}"
        );
        assert!(resp_create.contains("unsupported_schema"), "{resp_create}");
        assert!(
            resp_create.contains("#/properties/x/minimum"),
            "{resp_create}"
        );
        assert_eq!(serving.continuations.stored_count(), 0);

        // 2. Seed a clean trunk continuation.
        let ok_create = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name": "clean-trunk",
                "messages": [{"role": "user", "content": "shared trunk"}]
            }))
            .unwrap(),
            "",
        );
        assert!(
            ok_create.starts_with("HTTP/1.1 201 Created\r\n"),
            "{ok_create}"
        );
        assert_eq!(serving.continuations.stored_count(), 1);

        // 3. POST /v1/continuations/clean-trunk/append with inverted bounds -> 400.
        let bad_append =
            format!(r#"{{"messages":[{{"role":"user","content":"more"}}],"tools":{bad_tools}}}"#);
        let resp_append = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations/clean-trunk/append",
            bad_append.into_bytes(),
            "",
        );
        assert!(
            resp_append.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "{resp_append}"
        );
        assert!(resp_append.contains("unsupported_schema"), "{resp_append}");
        assert!(
            resp_append.contains("#/properties/x/minimum"),
            "{resp_append}"
        );
        assert_eq!(serving.continuations.stored_count(), 1);

        // 4. POST /v1/continuations/clean-trunk/fork where branch 0 is valid
        //    and branch 1 carries inverted bounds -> 400 atomic refusal (branch 0 not stored).
        let bad_fork = format!(
            r#"{{"branches":[{{"name":"good-arm","messages":[{{"role":"user","content":"ok"}}]}},{{"name":"bad-arm","messages":[{{"role":"user","content":"bad"}}],"tools":{bad_tools}}}]}}"#
        );
        let resp_fork = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/continuations/clean-trunk/fork",
            bad_fork.into_bytes(),
            "",
        );
        assert!(
            resp_fork.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "{resp_fork}"
        );
        assert!(resp_fork.contains("unsupported_schema"), "{resp_fork}");
        assert!(resp_fork.contains("#/properties/x/minimum"), "{resp_fork}");
        assert_eq!(
            serving.continuations.stored_count(),
            1,
            "failed fork must not commit sibling good-arm"
        );
    }
}
