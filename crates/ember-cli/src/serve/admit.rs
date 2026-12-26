//! `Serving`'s wave and lane admission; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// Pre-validated and pre-tokenized continuous DP-EP join waiting to admit
/// without re-parsing JSON or re-tokenizing on retry.
pub(in crate::serve) struct PreparedBatchJoin {
    pub(in crate::serve) conn: NetConn,
    pub(in crate::serve) lane: BatchLane,
    pub(in crate::serve) internal_self_test_lane: bool,
    pub(in crate::serve) enqueued_at: Option<std::time::Instant>,
}

/// Result of preparing a raw continuous DP-EP join before admission.
pub(in crate::serve) enum PreparedJoinOutcome {
    Prepared(Box<PreparedBatchJoin>),
    /// Background `dp-ep-prep` is currently preparing this stamped request
    /// (`Entry::InFlight`); caller should re-defer the raw row onto
    /// `deferred_joins` for the next wave boundary instead of blocking the GPU.
    PrepInFlight(BatchRow),
    Deferred(BatchRow),
    Refused,
}

/// Exact capacity condition that prevented admitting a prepared continuous
/// DP-EP join so callers report the true 503 code rather than re-probing pool
/// state after provisional leases have been dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve) enum AdmitWaitReason {
    FeatureSlotCapacity,
    PageLeaseBusy,
    SnapshotCapacity,
    VramTierBusy,
}

/// Result of admitting an already-prepared continuous DP-EP join.
pub(in crate::serve) enum PreparedBatchAdmission {
    Lane(Live),
    Wait {
        prepared: Box<PreparedBatchJoin>,
        reason: AdmitWaitReason,
    },
    Refused,
}

enum PreparedInnerOutcome {
    Lane(Live),
    Wait {
        prepared: PreparedBatchJoin,
        reason: AdmitWaitReason,
    },
    Refused {
        conn: NetConn,
    },
}

impl Serving {
    /// Admit one already-read completions request into a physical request slot.
    /// Refusals are answered here and return `Ok(None)`; they consume neither a
    /// lane, a page lease nor a generation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_one(
        &mut self,
        stream: std::net::TcpStream,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &str,
        slot: usize,
        lives: &mut [Live],
        allow_hit: bool,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<Option<BatchAdmission>> {
        self.admit_one_with_defer(
            stream,
            method,
            path,
            body,
            headers,
            slot,
            lives,
            allow_hit,
            false,
            false,
            enqueued_at,
        )
    }

    /// Variant of [`Self::admit_one`] that lets DP-EP mid-wave joins defer a
    /// large host-tier KV restore onto the async transfer engine so sibling
    /// lanes and peer GPUs never freeze on a synchronous H2D copy. Only that
    /// DP-EP join call may allow an internal boot-self-test lane; every other
    /// admission keeps the single-path test-control policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_one_with_defer(
        &mut self,
        stream: std::net::TcpStream,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &str,
        slot: usize,
        lives: &mut [Live],
        allow_hit: bool,
        defer_host_restore: bool,
        allow_internal_self_test_lane: bool,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<Option<BatchAdmission>> {
        Ok(
            match self.admit_one_attempt_with_policy(
                stream,
                method,
                path,
                body,
                headers,
                slot,
                lives,
                RefusalReply::Sent,
                allow_hit,
                defer_host_restore,
                allow_internal_self_test_lane,
                enqueued_at,
            )? {
                AdmissionAttempt::Lane(lane) => Some(BatchAdmission::Lane(lane)),
                AdmissionAttempt::Deferred(row) => Some(BatchAdmission::Deferred(row)),
                AdmissionAttempt::Wait(row) => Some(BatchAdmission::Wait(row)),
                AdmissionAttempt::Refused { conn } => {
                    // `Sent`: the refusal is already on the wire.
                    drop(conn);
                    None
                }
            },
        )
    }

    /// One admission attempt whose refusal is either sent immediately or held
    /// on the connection for a coordinated boundary. The caller keeps the
    /// request bytes, so a retried lane can be re-queued without a copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_one_attempt(
        &mut self,
        stream: std::net::TcpStream,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &str,
        slot: usize,
        lives: &mut [Live],
        reply: RefusalReply,
        allow_hit: bool,
        defer_host_restore: bool,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<AdmissionAttempt> {
        self.admit_one_attempt_with_policy(
            stream,
            method,
            path,
            body,
            headers,
            slot,
            lives,
            reply,
            allow_hit,
            defer_host_restore,
            false,
            enqueued_at,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_one_attempt_with_policy(
        &mut self,
        stream: std::net::TcpStream,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &str,
        slot: usize,
        lives: &mut [Live],
        reply: RefusalReply,
        allow_hit: bool,
        defer_host_restore: bool,
        allow_internal_self_test_lane: bool,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<AdmissionAttempt> {
        let mut conn = match reply {
            RefusalReply::Sent => NetConn::new(stream),
            RefusalReply::Deferred => NetConn::new_deferred(stream),
        };
        // The continuous/join seam builds its own connection from the row, so
        // the request's grant has to be recorded here too.
        grant_origin(&mut conn, &self.cors_origins, headers);
        // A row that cannot join, or whose route's own handler would refuse it
        // before generation (`batch_lane_refusal`, the Anthropic version gate),
        // is deferred to `handle`, which owns the surface's refusals.
        let shape = BatchShape::from_path(path);
        let batchable = batchable_chat_request(self.contract, method, path)
            && shape.is_some_and(|shape| !batch_lane_refusal(shape, path, headers));
        if !batchable {
            conn.disown();
            return Ok(AdmissionAttempt::Deferred((
                conn.stream,
                method.to_string(),
                path.to_string(),
                body.to_vec(),
                headers.to_string(),
            )));
        }
        let Some(lane) = prepare_batch_lane(self, &mut conn, headers, body, path) else {
            return Ok(AdmissionAttempt::Refused { conn });
        };
        // A request carrying a cache bypass or a forced dense arm is served by
        // the single-request path. The one exception is an internal text join
        // in a continuous DP-EP boot self-test: DP-EP has no synchronized
        // single-request fallback, and its lane admission below preserves the
        // self-test's cache bypass without enabling client test controls.
        let internal_self_test_lane =
            allow_internal_self_test_lane && lane.input.test.is_self_test();
        if (lane.input.test.needs_single_path() && !internal_self_test_lane) || lane.input.n > 1 {
            conn.disown();
            return Ok(AdmissionAttempt::Deferred((
                conn.stream,
                method.to_string(),
                path.to_string(),
                body.to_vec(),
                headers.to_string(),
            )));
        }
        // Towers keep the single path so a batch never mixes an encoder
        // graph into a decode step. Their page-0 prefill also invalidates
        // every stored prefix; `handle` drops those entries itself.
        if !lane.input.images.is_empty() || lane.input.audio.is_some() {
            conn.disown();
            return Ok(AdmissionAttempt::Deferred((
                conn.stream,
                method.to_string(),
                path.to_string(),
                body.to_vec(),
                headers.to_string(),
            )));
        }
        match self.admit_prepared_inner(
            PreparedBatchJoin {
                conn,
                lane,
                internal_self_test_lane,
                enqueued_at,
            },
            slot,
            lives,
            allow_hit,
            defer_host_restore,
        )? {
            PreparedInnerOutcome::Lane(live) => Ok(AdmissionAttempt::Lane(live)),
            // This single-request wait path disowns the stream and retries from
            // raw bytes (`continuous.rs`), recomputing the wait reason on retry
            // rather than emitting an immediate 503 here.
            PreparedInnerOutcome::Wait {
                mut prepared,
                reason: _,
            } => {
                prepared.conn.disown();
                Ok(AdmissionAttempt::Wait((
                    prepared.conn.stream,
                    method.to_string(),
                    path.to_string(),
                    body.to_vec(),
                    headers.to_string(),
                )))
            }
            PreparedInnerOutcome::Refused { conn } => Ok(AdmissionAttempt::Refused { conn }),
        }
    }

    /// Parse, validate, and tokenize one continuous DP-EP join once so it can
    /// be checked for cold shared-head pioneer gating and retried without
    /// repeating JSON parsing or tokenization.
    #[cfg(test)]
    pub(in crate::serve) fn prepare_dp_ep_join(
        &mut self,
        row: BatchRow,
        allow_internal_self_test_lane: bool,
    ) -> PreparedJoinOutcome {
        self.prepare_dp_ep_join_with_defer(row, allow_internal_self_test_lane, false)
    }

    /// Variant of [`Self::prepare_dp_ep_join`] that returns
    /// [`PreparedJoinOutcome::PrepInFlight`] without blocking when
    /// `defer_inflight_prep` is true and a DP-EP background prep worker is
    /// still tokenizing this stamped request.
    pub(in crate::serve) fn prepare_dp_ep_join_with_defer(
        &mut self,
        row: BatchRow,
        allow_internal_self_test_lane: bool,
        defer_inflight_prep: bool,
    ) -> PreparedJoinOutcome {
        let mut conn = NetConn::new(row.stream);
        grant_origin(&mut conn, &self.cors_origins, &row.headers);
        let shape = BatchShape::from_path(&row.path);
        let batchable = batchable_chat_request(self.contract, &row.method, &row.path)
            && shape.is_some_and(|shape| !batch_lane_refusal(shape, &row.path, &row.headers));
        if !batchable {
            conn.disown();
            return PreparedJoinOutcome::Deferred(BatchRow {
                stream: conn.stream,
                ..row
            });
        }
        let lane = match prepare_batch_lane_with_defer(
            self,
            &mut conn,
            &row.headers,
            &row.body,
            &row.path,
            defer_inflight_prep,
        ) {
            PrepareBatchLaneOutcome::Ready(lane) => lane,
            PrepareBatchLaneOutcome::PrepInFlight => {
                conn.disown();
                return PreparedJoinOutcome::PrepInFlight(BatchRow {
                    stream: conn.stream,
                    ..row
                });
            }
            PrepareBatchLaneOutcome::Refused => return PreparedJoinOutcome::Refused,
        };
        let internal_self_test_lane =
            allow_internal_self_test_lane && lane.input.test.is_self_test();
        if (lane.input.test.needs_single_path() && !internal_self_test_lane)
            || lane.input.audio.is_some()
        {
            conn.disown();
            return PreparedJoinOutcome::Deferred(BatchRow {
                stream: conn.stream,
                ..row
            });
        }
        let protocol = lane.reply.protocol();
        if lane.input.n > 1 {
            reply_generation_error(
                &mut conn,
                &mut self.metrics,
                protocol,
                400,
                "n > 1 is not supported in a DP-EP generation wave; send n = 1",
                "invalid_request_error",
                "dp_ep_unsupported_fanout",
            );
            return PreparedJoinOutcome::Refused;
        }
        if self.reject_dp_ep_unservable_images(&mut conn, protocol, &lane.input.images) {
            return PreparedJoinOutcome::Refused;
        }
        self.capture_request(&row.method, &row.path, &row.body, &row.headers);
        PreparedJoinOutcome::Prepared(Box::new(PreparedBatchJoin {
            conn,
            lane,
            internal_self_test_lane,
            enqueued_at: Some(row.enqueued_at),
        }))
    }

    /// Admit an already-prepared continuous DP-EP join into `slot`.
    #[cfg(test)]
    pub(in crate::serve) fn admit_prepared_dp_ep_join(
        &mut self,
        prepared: Box<PreparedBatchJoin>,
        slot: usize,
        lives: &mut [Live],
        allow_hit: bool,
        defer_host_restore: bool,
    ) -> Result<PreparedBatchAdmission> {
        self.admit_prepared_dp_ep_join_with_lookup(
            prepared,
            slot,
            lives,
            allow_hit,
            defer_host_restore,
            None,
        )
    }

    /// Admit an already-prepared continuous DP-EP join into `slot`, optionally
    /// reusing a non-mutating pre-admission [`CachedResidentLookup`] from Wide
    /// P2P hydration so `resident_prefix_lookup` runs once instead of twice.
    pub(in crate::serve) fn admit_prepared_dp_ep_join_with_lookup(
        &mut self,
        prepared: Box<PreparedBatchJoin>,
        slot: usize,
        lives: &mut [Live],
        allow_hit: bool,
        defer_host_restore: bool,
        cached_lookup: Option<CachedResidentLookup>,
    ) -> Result<PreparedBatchAdmission> {
        self.pending_resident_lookup = cached_lookup;
        let res = self.admit_prepared_inner(*prepared, slot, lives, allow_hit, defer_host_restore);
        self.pending_resident_lookup = None;
        self.pending_local_chain = None;
        Ok(match res? {
            PreparedInnerOutcome::Lane(live) => PreparedBatchAdmission::Lane(live),
            PreparedInnerOutcome::Wait { prepared, reason } => PreparedBatchAdmission::Wait {
                prepared: Box::new(prepared),
                reason,
            },
            PreparedInnerOutcome::Refused { conn } => {
                drop(conn);
                PreparedBatchAdmission::Refused
            }
        })
    }

    /// Snapshot the request-log admission diagnostics for one newly admitted
    /// lane: the current dual-mode execution mode (one atomic load) and, ONLY
    /// when `--request-log` is enabled on a dual-mode boot with uncached prompt
    /// tokens, the longest matching prefix held on any sibling DP rank.
    pub(in crate::serve) fn observe_admission_diagnostics(
        &self,
        ids: &[u32],
        cached_tokens: usize,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
        multimodal: bool,
    ) -> (
        Option<crate::dual_mode::ExecutionMode>,
        Option<u64>,
        Option<usize>,
    ) {
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return (None, None, None);
        };
        let admit_mode = Some(dm.active_mode());
        if self.metrics.request_log.is_none() || multimodal || cached_tokens >= ids.len() {
            return (admit_mode, None, None);
        }
        if !dm.has_any_parked_checkpoints() {
            return (admit_mode, Some(0), None);
        }
        let page_tokens = self.page_tokens.max(1);
        let dm_domain = crate::prefix_cache::CacheSalt::dual_mode_domain(cache_salt);
        let dm_chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
            &self.prompt_tokens,
            ids,
            page_tokens,
            dm_domain,
        );
        let allow_exact_resume = self.prefix_exact(true).full_hit();
        match dm.longest_peer_prefix(
            self.rank,
            dm_chain.hashes(),
            ids.len(),
            Some(ids),
            page_tokens,
            allow_exact_resume,
        ) {
            Some((tokens, owner)) => (admit_mode, Some(tokens as u64), Some(owner)),
            None => (admit_mode, Some(0), None),
        }
    }

    /// Whether continuous DP-EP admission may gate concurrent cold shared-head
    /// first turns behind one rank-local pioneer so siblings reuse the
    /// published shared preamble and keep their exact prompt-end checkpoints.
    pub(in crate::serve) fn dp_ep_cold_pioneer_enabled(&self) -> bool {
        self.prefix_cache
            && self.session_cache
            && !self.deterministic
            && self.kv_pool.is_some()
            && self.can_keep_cut_checkpoint()
            && self.prefix_restore_graph_declared()
            && self
                .prefix_boot
                .as_ref()
                .is_some_and(|boot| boot.unknown_reason().is_none())
    }

    /// Returns the world dual-mode handle when this DP-EP world is currently
    /// executing in `ExecutionMode::Narrow` and expected fleet occupancy fits
    /// within `leave_above_lanes`.
    pub(in crate::serve) fn narrow_fleet_within_cap(
        &self,
        local_lanes: usize,
    ) -> Option<Arc<crate::dual_mode::runtime::DualModeWorldState>> {
        let world = self.rank_world_ref()?;
        let dm = world.dual_mode_arc()?;
        if dm.active_mode() != crate::dual_mode::ExecutionMode::Narrow {
            return None;
        }
        let assigned = world.dp_ep_total_active_lanes();
        let fleet_est = if assigned > 0 {
            assigned.max(local_lanes)
        } else {
            local_lanes.saturating_mul(world.degree().max(1))
        };
        (fleet_est <= dm.policy().leave_above_lanes).then_some(dm)
    }

    /// Returns `Some(SharedHeadKey)` when `input` carries either:
    /// 1. an aligned shared system preamble (`shared_head == true`) that is not
    ///    yet resident in this rank's prefix cache, or
    /// 2. on an `--exact-continue` boot, an uncached exact prompt (or its
    ///    next uncached checkpoint boundary) so simultaneous identical-prompt
    ///    bursts gate behind one pioneer per exact digest while distinct
    ///    prompts carry distinct digests and admit without blocking, or
    /// 3. on an `--exact-resume` boot without `--exact-continue`, an uncached
    ///    multi-page checkpoint boundary (`>= 4 * page_tokens`) that the
    ///    pioneer will store, coalescing concurrent identical cold multi-page
    ///    prompts without gating distinct or short requests.
    #[cfg(test)]
    pub(in crate::serve) fn cold_shared_head_key(
        &self,
        input: &ChatInput,
        cohort: usize,
    ) -> Option<SharedHeadKey> {
        self.cold_shared_head_key_with_chain(input, cohort, None)
    }

    /// `BlockChain`-accelerated variant of [`Self::cold_shared_head_key`].
    ///
    /// When `precomputed_local_chain` matches the active boot's resident
    /// domain and page width, verifies whole-block prefix matches in `O(1)`
    /// via the cumulative SHA-256 chain hash plus the `< page_tokens` tail
    /// instead of scanning `1.6 MB+` `starts_with` token slices per entry.
    pub(in crate::serve) fn cold_shared_head_key_with_chain(
        &self,
        input: &ChatInput,
        cohort: usize,
        precomputed_local_chain: Option<&std::sync::Arc<crate::session_cache::BlockChain>>,
    ) -> Option<SharedHeadKey> {
        if !self.dp_ep_cold_pioneer_enabled()
            || input.ids.is_empty()
            || input.test.bypasses_cache()
            || !input.images.is_empty()
            || input.audio.is_some()
        {
            return None;
        }
        let page = self.page_tokens.max(1);
        let masked =
            input.packed_grammar.is_some() || self.masks_native_request(input.native.as_deref());
        let forced_dense = self.prefills_dense(input.logprobs.is_some(), &input.sampling);
        let requires_spec = self.requires_spec_checkpoint(cohort.max(1), forced_dense, masked);
        let arm = if requires_spec {
            StateArm::Speculative
        } else {
            StateArm::Dense
        };
        let render = prefix_render(input.reasoning_expected, &self.render);
        let cache_salt = input.cache_salt;
        let local_domain = self.prefix_boot.as_ref().map(|boot| {
            boot.key_with_salt(Vec::new(), render, cache_salt)
                .domain_digest()
        });
        let local_chain = precomputed_local_chain.and_then(|chain| {
            let domain = local_domain?;
            (chain.block_tokens() == page
                && chain.domain() == domain
                && chain.tokens() == input.ids.len())
            .then_some(chain.as_ref())
        });
        let has_resident_prefix = |span: usize| -> bool {
            if self.cached.is_empty() {
                return false;
            }
            let head = &input.ids[..span];
            let last = head[span - 1];
            let mid = span >> 1;
            let mid_tok = head[mid];
            let full_blocks = span / page;
            let tail_start = full_blocks * page;
            let expected_block_hash = local_chain
                .filter(|lc| full_blocks > 0 && lc.blocks() >= full_blocks)
                .map(|lc| lc.hashes()[full_blocks - 1]);
            let matches_entry = |entry: &crate::serve::cache::CachedPrefix| {
                if entry.poisoned
                    || entry.lease.is_none()
                    || (requires_spec && entry.arm == StateArm::Dense)
                    || entry.key.prefix.render != render
                    || entry.key.cache_salt() != cache_salt
                    || entry.key.span() < span
                    || entry.key.prefix.tokens.get(span - 1) != Some(&last)
                    || entry.key.prefix.tokens.get(mid) != Some(&mid_tok)
                {
                    return false;
                }
                if let (Some(expected), Some(domain), Some(ec)) =
                    (expected_block_hash, local_domain, entry.chain.as_deref())
                {
                    if ec.block_tokens() == page
                        && ec.domain() == domain
                        && ec.blocks() >= full_blocks
                    {
                        if ec.hashes()[full_blocks - 1] != expected {
                            return false;
                        }
                        debug_assert_eq!(entry.key.prefix.tokens[..tail_start], head[..tail_start]);
                        return entry.key.prefix.tokens[tail_start..span] == head[tail_start..span];
                    }
                }
                entry.key.prefix.tokens.starts_with(head)
            };
            if let Some(hit) = self.resident_chain_index.try_has_resident_prefix(
                &self.cached,
                page,
                span,
                local_domain,
                expected_block_hash.as_ref(),
                matches_entry,
            ) {
                return hit;
            }
            self.cached.iter().any(matches_entry)
        };
        let boundary = if input.shared_head {
            if input.session_boundary == 0 {
                return None;
            }
            let aligned = input.session_boundary / page * page;
            if aligned < page || aligned > input.ids.len() || has_resident_prefix(aligned) {
                return None;
            }
            aligned
        } else if self.continue_allowed() {
            let prompt_len = input.ids.len();
            if has_resident_prefix(prompt_len) {
                return None;
            }
            let exact =
                self.prefix_exact_for_budget(input.exact_end_ok, input.budget.max(1) as u32, false);
            // Match `resolve_admission_checkpoint`: a cold miss with a non-zero
            // whole-page `session_boundary` publishes that whole-page floor
            // first so concurrent cold primers/first turns coalesce on the
            // shared preamble rather than on private sub-page tails. Only cold
            // sub-page prompts (`session_boundary == 0`) or warm continuations
            // (once `cold_boundary` is resident) promote to `replay_anchor`.
            let cold_candidate = if input.session_boundary == 0
                && input.replay_anchor > 0
                && input.replay_anchor < prompt_len
            {
                input.replay_anchor
            } else {
                input.session_boundary
            };
            let cold_boundary = self.mtp_store_boundary(prompt_len, cold_candidate, 0, exact);
            if cold_boundary == 0 || cold_boundary > prompt_len {
                return None;
            }
            if cold_boundary < prompt_len && has_resident_prefix(cold_boundary) {
                let warm_candidate =
                    if input.replay_anchor > cold_boundary && input.replay_anchor < prompt_len {
                        input.replay_anchor
                    } else {
                        cold_candidate
                    };
                let hit_boundary =
                    self.mtp_store_boundary(prompt_len, warm_candidate, cold_boundary, exact);
                if hit_boundary == 0 || hit_boundary > prompt_len {
                    return None;
                }
                if hit_boundary < prompt_len && has_resident_prefix(hit_boundary) {
                    let ext_boundary =
                        self.mtp_store_boundary(prompt_len, warm_candidate, hit_boundary, exact);
                    if ext_boundary != prompt_len {
                        return None;
                    }
                    prompt_len
                } else {
                    hit_boundary
                }
            } else {
                cold_boundary
            }
        } else if self.full_hit_allowed() {
            let prompt_len = input.ids.len();
            let exact =
                self.prefix_exact_for_budget(input.exact_end_ok, input.budget.max(1) as u32, false);
            let cold_boundary =
                self.mtp_store_boundary(prompt_len, input.session_boundary, 0, exact);
            let min_cold_boundary = page.saturating_mul(4);
            if cold_boundary < min_cold_boundary
                || cold_boundary > prompt_len
                || has_resident_prefix(cold_boundary)
            {
                return None;
            }
            cold_boundary
        } else {
            return None;
        };
        let key = SharedHeadKey {
            boundary,
            digest: digest_shared_head_tokens_with_salt(&input.ids[..boundary], cache_salt),
            arm,
            reasoning_expected: input.reasoning_expected,
        };
        if self.narrow_fleet_within_cap(cohort).is_some_and(|dm| {
            dm.has_narrow_published_head(key.as_narrow_key())
                || (!requires_spec
                    && dm.has_narrow_published_head(
                        SharedHeadKey {
                            arm: StateArm::Speculative,
                            ..key
                        }
                        .as_narrow_key(),
                    ))
        }) {
            return None;
        }
        Some(key)
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_prepared_inner(
        &mut self,
        prepared: PreparedBatchJoin,
        slot: usize,
        lives: &mut [Live],
        allow_hit: bool,
        defer_host_restore: bool,
    ) -> Result<PreparedInnerOutcome> {
        let PreparedBatchJoin {
            mut conn,
            lane,
            internal_self_test_lane,
            enqueued_at,
        } = prepared;
        let BatchLane {
            input,
            session,
            req,
            reply,
            stamp,
            precomputed_local_chain,
            precomputed_dm_chain,
        } = lane;
        let protocol = reply.protocol();
        if reject_mixed_settings(
            &mut conn,
            &mut self.metrics,
            protocol,
            lives,
            &input,
            self.decode_shared_sampling,
        ) {
            return Ok(PreparedInnerOutcome::Refused { conn });
        }
        // A pooled lane draws from the global pool, so it has no static
        // window. Without a pool the window follows the request: admission
        // picks a free base in the whole backing, and a request larger than
        // that backing is the typed `context_limit` refusal. A request that
        // merely does not fit beside the live lanes is parked (`Wait`) and
        // retried after a lane releases pages, never refused by construction.
        if let Err(e) = crate::contract_stage::check_declared_context(
            input.ids.len(),
            input.budget,
            self.context_limit_tokens(),
        ) {
            reply_generation_error(
                &mut conn,
                &mut self.metrics,
                protocol,
                400,
                &e.to_string(),
                "invalid_request_error",
                "context_limit",
            );
            return Ok(PreparedInnerOutcome::Refused { conn });
        }
        let vision_feature_lease = if input.images.is_empty() {
            None
        } else {
            match self.feature_slots.acquire_lease() {
                Some(lease) => Some(lease),
                None => {
                    return Ok(PreparedInnerOutcome::Wait {
                        prepared: PreparedBatchJoin {
                            conn,
                            lane: BatchLane {
                                input,
                                session,
                                req,
                                reply,
                                stamp,
                                precomputed_local_chain,
                                precomputed_dm_chain,
                            },
                            internal_self_test_lane,
                            enqueued_at,
                        },
                        reason: AdmitWaitReason::FeatureSlotCapacity,
                    });
                }
            }
        };
        let mut page_base = slot as i64 * self.pages_per_request();
        if self.kv_pool.is_none() {
            let active: Vec<(i64, usize)> = live_windows_for(self.page_tokens, lives)
                .into_iter()
                .map(|(base, pages, _)| (base, pages))
                .collect();
            match place_page_window(
                self.page_tokens as u32,
                input.ids.len(),
                input.budget.max(1) as u32,
                self.backed_pages(),
                &self.cached,
                &active,
            ) {
                PagePlacement::Fit(base) => page_base = base,
                PagePlacement::Wait => {
                    return Ok(PreparedInnerOutcome::Wait {
                        prepared: PreparedBatchJoin {
                            conn,
                            lane: BatchLane {
                                input,
                                session,
                                req,
                                reply,
                                stamp,
                                precomputed_local_chain,
                                precomputed_dm_chain,
                            },
                            internal_self_test_lane,
                            enqueued_at,
                        },
                        reason: AdmitWaitReason::PageLeaseBusy,
                    });
                }
                PagePlacement::TooLarge(e) => {
                    reply_generation_error(
                        &mut conn,
                        &mut self.metrics,
                        protocol,
                        400,
                        &e.to_string(),
                        "invalid_request_error",
                        "context_limit",
                    );
                    return Ok(PreparedInnerOutcome::Refused { conn });
                }
            }
        }
        // A batch lane is a physical lane, never the single path. Both
        // allocators give a lane disjoint physical pages (static slice or pool
        // lease), and admission refuses a restore over a live range, so the
        // page-rebinding capability docs/68 §12 requires is measured on both.
        let ownership = PrefixOwnership::Batch {
            lane: slot,
            max_batch: self.max_batch,
            page_rebinding_measured: true,
        };
        let masked =
            input.packed_grammar.is_some() || self.masks_native_request(input.native.as_deref());
        self.host_restore_defer = defer_host_restore;
        self.pending_local_chain = precomputed_local_chain.clone();
        let defer_on_vram_busy = !lives.is_empty();
        let admission = if internal_self_test_lane {
            // Generic batch admission has no test-control parameter because
            // those rows ordinarily defer. Keep the real slot, live-lane set
            // and cohort here, but pass the internal mark through PX3's
            // existing user-opt-out input instead of dropping the bypass.
            let owner = self.cache_events.begin_owner();
            let mut result = self.prefix_admit_inner_checked(
                reply.prefix_route(),
                lives,
                slot,
                &input.ids,
                input.budget.max(1) as u32,
                input.streaming,
                input.reasoning_expected,
                &input.images,
                input.audio.is_some(),
                ownership,
                page_base,
                allow_hit,
                self.requires_spec_checkpoint(
                    lives.len() + 1,
                    self.prefills_dense(input.logprobs.is_some(), &input.sampling),
                    masked,
                ),
                input.test.bypasses_cache(),
                input.cache_salt,
                defer_on_vram_busy,
            );
            match result.as_mut() {
                Ok(admission) => admission.cache_owner = owner,
                Err(_) => self.cache_events.forget(owner),
            }
            self.cache_events.end_owner(owner);
            if self.session_cache {
                if let Ok(admission) = &result {
                    let hit = admission.resume.prefix_len;
                    self.metrics.session_hit_tokens += hit as u64;
                    self.metrics.session_miss_tokens += input.ids.len().saturating_sub(hit) as u64;
                    self.metrics.session_suffix_tokens +=
                        input.ids.len().saturating_sub(hit) as u64;
                    self.metrics.session_admission_misses += 1;
                }
            }
            result
        } else {
            self.prefix_admit_with_cohort_arm_and_salt_vram_gate(
                reply.prefix_route(),
                lives,
                slot,
                &input.ids,
                input.budget.max(1) as u32,
                input.streaming,
                input.reasoning_expected,
                &input.images,
                input.audio.is_some(),
                ownership,
                page_base,
                allow_hit,
                // The join is priced against the lanes already live plus itself;
                // `lives.len() + 1` is the prefill cohort the caller stages at.
                self.requires_spec_checkpoint(
                    lives.len() + 1,
                    self.prefills_dense(input.logprobs.is_some(), &input.sampling),
                    masked,
                ),
                input.cache_salt,
                defer_on_vram_busy,
            )
        };
        self.pending_local_chain = None;
        self.pending_resident_lookup = None;
        self.host_restore_defer = false;
        let admission = match admission {
            Ok(admission) => admission,
            Err(cache_admit::PrefixAdmitDefer::VramTierBusy) => {
                return Ok(PreparedInnerOutcome::Wait {
                    prepared: PreparedBatchJoin {
                        conn,
                        lane: BatchLane {
                            input,
                            session,
                            req,
                            reply,
                            stamp,
                            precomputed_local_chain,
                            precomputed_dm_chain,
                        },
                        internal_self_test_lane,
                        enqueued_at,
                    },
                    reason: AdmitWaitReason::VramTierBusy,
                });
            }
            Err(cache_admit::PrefixAdmitDefer::NoRow) => {
                if !lives.is_empty() {
                    return Ok(PreparedInnerOutcome::Wait {
                        prepared: PreparedBatchJoin {
                            conn,
                            lane: BatchLane {
                                input,
                                session,
                                req,
                                reply,
                                stamp,
                                precomputed_local_chain,
                                precomputed_dm_chain,
                            },
                            internal_self_test_lane,
                            enqueued_at,
                        },
                        reason: AdmitWaitReason::SnapshotCapacity,
                    });
                }
                reply_capacity_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    "no snapshot row is currently available; retry after active requests finish",
                    "snapshot_capacity",
                );
                return Ok(PreparedInnerOutcome::Refused { conn });
            }
        };
        let mut resume = admission.resume;
        let prefix_ticket = admission.ticket;
        let prefix_view = admission.view;
        if let Some(miss) = input.prefix_requirement.check(
            resume.prefix_len,
            input.ids.len(),
            self.page_tokens,
            self.exact_continue,
        ) {
            self.prefix_abandon_prelaunch_lane(
                slot as i64,
                prefix_ticket,
                resume.prefix_slot,
                resume.snapshot_slot,
            );
            reply_prefix_cache_miss(&mut conn, &mut self.metrics, protocol, miss);
            return Ok(PreparedInnerOutcome::Refused { conn });
        }
        // A deferred host return has no resident source entry and no suffix
        // lease yet. Its image, destination pages and row live exclusively in
        // the host tier until the all-ready step plan promotes it; taking a
        // lease here would hold pool pages across the wait for no consumer.
        let host_pending = resume.prefix_slot == HOST_RETURN_PENDING_SLOT;
        let restored = resume.prefix_len / self.page_tokens.max(1);
        // The batch chat path grows its page table at decode boundaries
        // (`grow_decode_pages`), so it reserves only the prompt plus one page.
        // Reclaim unpinned VRAM `peer_block_cache` ahead of `HostVmm` spill
        // (and idle stored prefixes before a tight pool refuses the request);
        // the growth helper then funds the quantum or falls back to the prompt.
        if self.kv_pool.is_some() && !host_pending {
            let want = pooled_admission_pages(
                self.page_tokens,
                input.ids.len(),
                input.budget.max(1) as u32,
                restored,
                true,
            );
            self.ensure_live_kv_headroom(want);
        }
        let mut pool_admission = match self.kv_pool.as_ref().filter(|_| !host_pending) {
            Some(pool) => match kv_pool_lease_growable_request_for(
                pool,
                self.page_tokens,
                input.ids.len(),
                input.budget.max(1) as u32,
                restored,
            ) {
                Ok(admission) => Some(admission),
                Err(e) => {
                    self.prefix_abandon_prelaunch_lane(
                        slot as i64,
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    reject_kv_pool_exhausted(&mut conn, &mut self.metrics, protocol, &e);
                    return Ok(PreparedInnerOutcome::Refused { conn });
                }
            },
            None => None,
        };
        if let Some(admission) = pool_admission.as_mut() {
            self.clear_lease_pages(&mut admission.lease);
        }
        let (pool_pages, pool_lease) = match pool_admission {
            Some(admission) => match self.compose_pool_pages(&resume, admission) {
                Ok((pages, lease)) => (pages, Some(lease)),
                Err(e) => {
                    self.prefix_abandon_prelaunch_lane(
                        slot as i64,
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    serve_err!("[  warn  ] restore composition failed: {e:#}");
                    reply_generation_error(
                        &mut conn,
                        &mut self.metrics,
                        protocol,
                        500,
                        &format!("{e:#}"),
                        "server_error",
                        "restore_compose",
                    );
                    return Ok(PreparedInnerOutcome::Refused { conn });
                }
            },
            None => (Vec::new(), None),
        };
        // The allocator already proved the page ids are disjoint; the legacy
        // range-overlap lease is only for the static-slice path.
        if self.kv_pool.is_none() && !host_pending {
            if let Err(e) = self.lease_admission(
                lives,
                &input.ids,
                input.budget.max(1) as u32,
                &mut resume,
                self.lane_page_ceiling(slot),
            ) {
                self.prefix_abandon_prelaunch_lane(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                crate::serve_log::log_request_rejected(format_args!("{e:#}"));
                reply_capacity_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    "the requested KV pages are still in use; retry after active requests finish",
                    "page_lease_busy",
                );
                return Ok(PreparedInnerOutcome::Refused { conn });
            }
        }
        let chunk = ChunkMeta::stamped(&self.model_id, &stamp);
        conn.bind_direct(reply.envelope_id(&chunk));
        let arm_provenance = self.capture.is_some()
            && !self
                .self_test
                .as_ref()
                .is_some_and(|state| state.window_active());
        let mut packed_mask = match self.build_admission_mask_lane(
            input.native.as_deref(),
            input.packed_grammar,
            input.reasoning_expected,
            &input.token_stops,
        ) {
            Ok(mask) => mask,
            Err(error) => {
                self.prefix_abandon_prelaunch_lane(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(error);
            }
        };
        let native = input.native.map(|config| {
            let mut stream = NativeStream::new(config, &chunk.id);
            stream.mask = packed_mask.take();
            if arm_provenance {
                stream.arm_provenance();
            }
            stream
        });
        let lanes_at_admission = active_lanes(&self.metrics);
        let budget = input.budget.max(1) as u32;
        let had_images = !input.images.is_empty();
        let checkpoint = self.resolve_admission_checkpoint(
            &input.ids,
            budget,
            input.session_boundary,
            input.own_session_boundary,
            input.replay_anchor,
            input.shared_head,
            input.exact_end_ok,
            (resume.prefix_len > 0).then_some(resume.prefix_slot),
            resume.prefix_len,
            input.test.bypasses_cache() || had_images,
        );
        let (admit_exec_mode, peer_best_tokens, peer_best_rank) = self
            .observe_admission_diagnostics(
                input.ids.as_slice(),
                resume.prefix_len,
                input.cache_salt,
                had_images || !input.media.is_empty(),
            );
        let priority = priority_from_req(&req);
        Ok(PreparedInnerOutcome::Lane(Live {
            sink: LaneSink::new(conn).at_slot(slot as i64),
            lane_uid: crate::dual_mode::live::next_live_lane_uid(),
            req,
            reply,
            stamp,
            ids: input.ids,
            budget,
            eos: input.eos,
            holdback: TokenHoldback::new(&input.token_stops),
            token_stops: input.token_stops,
            sampling: input.sampling,
            out: Vec::new(),
            timing: LaneTiming::default(),
            logprobs: input.logprobs,
            logprob_entries: Vec::new(),
            stream_logprobs: StreamLogprobs::default(),
            grammar: input.grammar,
            tool: input.tool,
            native,
            packed_mask,
            reasoning_expected: input.reasoning_expected,
            cache_salt: input.cache_salt,
            logprob_answer_started: !input.reasoning_expected,
            streaming: input.streaming,
            sent: 0,
            publication: PublicationState::default(),
            gone: false,
            cache_boundary: resume.prefix_len,
            session_boundary: checkpoint.session_boundary,
            own_session_boundary: checkpoint.own_session_boundary,
            replay_anchor: checkpoint.replay_anchor,
            structural_shared_boundary: input.structural_shared_boundary,
            dual_checkpoint: None,
            exact_end_ok: checkpoint.exact_end_ok,
            cold_reply_head: checkpoint.cold_reply_head,
            cold_shared_head: checkpoint.cold_shared_head,
            probed_trailing_anchor: checkpoint.probed_trailing_anchor,
            suppressed_trailing_anchor: checkpoint.suppressed_trailing_anchor,
            shared_head_pioneer: None,
            resume,
            prefix_ticket,
            hit_refused: false,
            prefix_view,
            pages: pool_pages,
            pool_lease,
            prefix_tag: 0,
            published_prefix_pages: 0,
            early_prefix_attempted: false,
            early_prefix_slot: None,
            slot: slot as i64,
            state_slot: self.live_state_slot(slot as i64),
            pending: -1,
            stopped: false,
            done: false,
            finish_detail: None,
            steps: 0,
            started: std::time::Instant::now(),
            chunk,
            sent_role: false,
            reasoning_sent: 0,
            stream_keepalive: std::time::Duration::ZERO,
            include_usage: input.include_usage,
            include_timings: input.include_timings,
            continuous_usage_stats: input.continuous_usage_stats,
            stream_usage_sent: 0,
            mtp: None,
            mtp_launches: 0,
            mtp_prefill: None,
            state_arm: StateArm::Dense,
            checkpoint_arm: admission.checkpoint_arm,
            host_origin: admission.host_origin,
            prefill_cohort: 1,
            failure: None,
            completion: None,
            chat_group: None,
            generated: 0,
            prefill: None,
            per_request: RequestTiming {
                enqueued_at,
                cache_owner: admission.cache_owner,
                admit_exec_mode,
                peer_best_tokens,
                peer_best_rank,
                ..RequestTiming::default()
            },
            active: Some(ActiveRequests::enter(&self.metrics)),
            lanes_at_admission,
            session,
            images: input.images,
            media: input.media,
            had_images,
            vision_feature_lease,
            sharded_kv_active: false,
            priority,
            failure_bundle: None,
        }))
    }

    /// Admit every candidate in one wave decision.
    ///
    /// Prefix admission runs in lane order so each lane's snapshot/restore sees
    /// the lanes planned before it. A reservation is *reported* to the wave
    /// plan: the step-0 report carries every lane's reserved span and the
    /// step-0 plan returns the restore every rank executes, demoting every hit
    /// the world refused. The pooled cohort lease is therefore deferred to
    /// [`Self::lease_pooled_wave`], after the plan and any demotion, so a
    /// demoted lane asks for its whole window rather than a hit's suffix. The
    /// static path commits its windows here, in lane order, and a demotion
    /// re-leases the fresh window. Any failure returns a
    /// [`WaveAdmissionFailure`] carrying every row that still needs an answer;
    /// the caller releases the partial `lives` and answers the cohort with one
    /// typed error.
    pub(crate) fn admit_wave(
        &mut self,
        candidates: Vec<WaveCandidate>,
    ) -> std::result::Result<Vec<Live>, WaveAdmissionFailure> {
        self.admit_wave_with_defer(candidates, false)
    }

    /// Variant of [`Self::admit_wave`] that lets DP-EP waves defer large
    /// host-tier KV restores onto the async transfer engine so ready sibling
    /// lanes and peer GPUs start prefill and decode immediately.
    pub(crate) fn admit_wave_with_defer(
        &mut self,
        candidates: Vec<WaveCandidate>,
        defer_host_restore: bool,
    ) -> std::result::Result<Vec<Live>, WaveAdmissionFailure> {
        // One wave's armed test refusal. It returns the exact typed error the
        // real page-window / snapshot-ring paths return, after the same gate
        // vote, but before any reservation; the world-state digest therefore
        // proves the failed wave left nothing behind.
        #[cfg(test)]
        if let Some(refusal) = self.forced_admission_refusal.take() {
            let error = match refusal {
                crate::serve::ForcedAdmissionRefusal::PageLeaseBusy => {
                    anyhow::Error::new(PageLeaseBusy)
                }
                crate::serve::ForcedAdmissionRefusal::SnapshotCapacity => {
                    anyhow::Error::new(SnapshotCapacity)
                }
            };
            return Err(WaveAdmissionFailure {
                error,
                unadmitted: candidates,
                lives: Vec::new(),
            });
        }
        let pooled = self.kv_pool.is_some();
        let mut pending = candidates.into_iter();
        let mut lives: Vec<Live> = Vec::new();
        while let Some(mut candidate) = pending.next() {
            // Admission of one 164k-token lane (page lease, prefix lookup,
            // state row) is visible work; peers waiting at the wave's step-0
            // plan reset their dead-rank bound on it.
            self.note_plan_progress();
            let budget = candidate.input.budget.max(1) as u32;
            let mut page_base = candidate.page_base;
            if !pooled {
                let active: Vec<(i64, usize)> = live_windows_for(self.page_tokens, &lives)
                    .into_iter()
                    .map(|(base, pages, _)| (base, pages))
                    .collect();
                match place_page_window(
                    self.page_tokens as u32,
                    candidate.input.ids.len(),
                    budget,
                    self.backed_pages(),
                    &self.cached,
                    &active,
                ) {
                    PagePlacement::Fit(base) => page_base = base,
                    PagePlacement::Wait => {
                        let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                        unadmitted.push(candidate);
                        unadmitted.extend(pending);
                        return Err(WaveAdmissionFailure {
                            error: anyhow::Error::new(PageLeaseBusy),
                            unadmitted,
                            lives,
                        });
                    }
                    PagePlacement::TooLarge(error) => {
                        let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                        unadmitted.push(candidate);
                        unadmitted.extend(pending);
                        return Err(WaveAdmissionFailure {
                            error,
                            unadmitted,
                            lives,
                        });
                    }
                }
            }
            let vision_feature_lease = if candidate.input.images.is_empty() {
                None
            } else {
                match self.feature_slots.acquire_lease() {
                    Some(lease) => Some(lease),
                    None => {
                        let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                        unadmitted.push(candidate);
                        unadmitted.extend(pending);
                        return Err(WaveAdmissionFailure {
                            error: anyhow::Error::new(FeatureSlotCapacity),
                            unadmitted,
                            lives,
                        });
                    }
                }
            };
            let masked = candidate.input.packed_grammar.is_some()
                || self.masks_native_request(candidate.input.native.as_deref());
            self.host_restore_defer = defer_host_restore;
            let admission = self.prefix_admit_with_cohort_arm_and_salt(
                candidate.reply.prefix_route(),
                &lives,
                lives.len(),
                &candidate.input.ids,
                budget,
                candidate.input.streaming,
                candidate.input.reasoning_expected,
                &candidate.input.images,
                candidate.input.audio.is_some(),
                candidate.ownership,
                page_base,
                // Every candidate attempts its local restore. The admission
                // plan then decides from the spans the ranks actually
                // reserved, so a local check that refuses (aliased pages, a
                // window conflict, no row) is reported as the miss it is
                // instead of being applied after a planned hit.
                true,
                // The cohort this wave will prefill, not the lanes admitted so
                // far: every lane is staged at this width, so a dense-staged
                // checkpoint is the wave's own arm.
                self.requires_spec_checkpoint(
                    lives.len() + 1 + pending.len(),
                    self.prefills_dense(
                        candidate.input.logprobs.is_some(),
                        &candidate.input.sampling,
                    ),
                    masked,
                ),
                candidate.input.cache_salt,
            );
            self.host_restore_defer = false;
            let admission = match admission {
                Ok(admission) => admission,
                Err(PrefixNoRow) => {
                    let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                    unadmitted.push(candidate);
                    unadmitted.extend(pending);
                    return Err(WaveAdmissionFailure {
                        error: anyhow::Error::new(SnapshotCapacity),
                        unadmitted,
                        lives,
                    });
                }
            };
            let mut resume = admission.resume;
            let prefix_ticket = admission.ticket;
            let prefix_view = admission.view;
            if let Some(miss) = candidate.input.prefix_requirement.check(
                resume.prefix_len,
                candidate.input.ids.len(),
                self.page_tokens,
                self.exact_continue,
            ) {
                self.prefix_abandon_prelaunch_lane(
                    lives.len() as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                let mut conn = candidate.conn;
                reply_prefix_cache_miss(
                    &mut conn,
                    &mut self.metrics,
                    candidate.reply.protocol(),
                    miss,
                );
                continue;
            }
            let host_pending = resume.prefix_slot == HOST_RETURN_PENDING_SLOT;
            if !pooled && !host_pending {
                let ceiling = self.lane_page_ceiling(lives.len());
                if let Err(error) = self.lease_admission(
                    &mut lives,
                    &candidate.input.ids,
                    budget,
                    &mut resume,
                    ceiling,
                ) {
                    self.prefix_abandon_prelaunch_lane(
                        lives.len() as i64,
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                    unadmitted.push(candidate);
                    unadmitted.extend(pending);
                    return Err(WaveAdmissionFailure {
                        error: anyhow::Error::new(PageLeaseBusy)
                            .context(format!("the placed window was refused: {error:#}")),
                        unadmitted,
                        lives,
                    });
                }
            }
            let mut packed_mask = match self.build_admission_mask_lane(
                candidate.input.native.as_deref(),
                candidate.input.packed_grammar.take(),
                candidate.input.reasoning_expected,
                &candidate.input.token_stops,
            ) {
                Ok(mask) => mask,
                Err(error) => {
                    self.prefix_abandon_prelaunch_lane(
                        lives.len() as i64,
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    let mut unadmitted = Vec::with_capacity(pending.len() + 1);
                    unadmitted.push(candidate);
                    unadmitted.extend(pending);
                    return Err(WaveAdmissionFailure {
                        error,
                        unadmitted,
                        lives,
                    });
                }
            };
            let WaveCandidate {
                stamp,
                session,
                conn,
                req,
                reply,
                input,
                enqueued_at,
                ..
            } = candidate;
            let chunk = ChunkMeta::stamped(&self.model_id, &stamp);
            conn.bind_direct(reply.envelope_id(&chunk));
            let arm_provenance = self.capture.is_some()
                && !self
                    .self_test
                    .as_ref()
                    .is_some_and(|state| state.window_active());
            let native = input.native.map(|config| {
                let mut stream = NativeStream::new(config, &chunk.id);
                stream.mask = packed_mask.take();
                if arm_provenance {
                    stream.arm_provenance();
                }
                stream
            });
            let had_images = !input.images.is_empty();
            let checkpoint = self.resolve_admission_checkpoint(
                &input.ids,
                budget,
                input.session_boundary,
                input.own_session_boundary,
                input.replay_anchor,
                input.shared_head,
                input.exact_end_ok,
                (resume.prefix_len > 0).then_some(resume.prefix_slot),
                resume.prefix_len,
                input.test.bypasses_cache() || had_images,
            );
            let (admit_exec_mode, peer_best_tokens, peer_best_rank) = self
                .observe_admission_diagnostics(
                    input.ids.as_slice(),
                    resume.prefix_len,
                    input.cache_salt,
                    had_images || !input.media.is_empty(),
                );
            let priority = priority_from_req(&req);
            lives.push(Live {
                sink: LaneSink::new(conn),
                lane_uid: crate::dual_mode::live::next_live_lane_uid(),
                req,
                reply,
                stamp,
                ids: input.ids,
                budget,
                eos: input.eos,
                holdback: TokenHoldback::new(&input.token_stops),
                token_stops: input.token_stops,
                sampling: input.sampling,
                out: Vec::new(),
                timing: LaneTiming::default(),
                logprobs: input.logprobs,
                logprob_entries: Vec::new(),
                stream_logprobs: StreamLogprobs::default(),
                grammar: input.grammar,
                tool: input.tool,
                native,
                packed_mask,
                reasoning_expected: input.reasoning_expected,
                logprob_answer_started: !input.reasoning_expected,
                streaming: input.streaming,
                sent: 0,
                publication: PublicationState::default(),
                gone: false,
                cache_boundary: resume.prefix_len,
                session_boundary: checkpoint.session_boundary,
                own_session_boundary: checkpoint.own_session_boundary,
                replay_anchor: checkpoint.replay_anchor,
                structural_shared_boundary: input.structural_shared_boundary,
                dual_checkpoint: None,
                exact_end_ok: checkpoint.exact_end_ok,
                cold_reply_head: checkpoint.cold_reply_head,
                cold_shared_head: checkpoint.cold_shared_head,
                probed_trailing_anchor: checkpoint.probed_trailing_anchor,
                suppressed_trailing_anchor: checkpoint.suppressed_trailing_anchor,
                shared_head_pioneer: None,
                cache_salt: input.cache_salt,
                resume,
                prefix_ticket,
                hit_refused: false,
                prefix_view,
                pages: Vec::new(),
                pool_lease: None,
                prefix_tag: 0,
                published_prefix_pages: 0,
                early_prefix_attempted: false,
                early_prefix_slot: None,
                slot: 0,
                state_slot: 1,
                pending: -1,
                stopped: false,
                done: false,
                finish_detail: None,
                steps: 0,
                #[cfg(not(test))]
                started: std::time::Instant::now(),
                #[cfg(test)]
                started: sample_clock::stamp(std::time::Instant::now()),
                chunk,
                sent_role: false,
                reasoning_sent: 0,
                stream_keepalive: std::time::Duration::ZERO,
                include_usage: input.include_usage,
                include_timings: input.include_timings,
                continuous_usage_stats: input.continuous_usage_stats,
                stream_usage_sent: 0,
                mtp: None,
                mtp_launches: 0,
                mtp_prefill: None,
                state_arm: StateArm::Dense,
                checkpoint_arm: admission.checkpoint_arm,
                host_origin: admission.host_origin,
                prefill_cohort: 1,
                failure: None,
                completion: None,
                chat_group: None,
                generated: 0,
                prefill: None,
                per_request: RequestTiming {
                    enqueued_at: Some(enqueued_at),
                    cache_owner: admission.cache_owner,
                    admit_exec_mode,
                    peer_best_tokens,
                    peer_best_rank,
                    ..RequestTiming::default()
                },
                active: Some(ActiveRequests::enter(&self.metrics)),
                lanes_at_admission: u16::try_from(lives.len()).unwrap_or(u16::MAX),
                session,
                images: input.images,
                media: input.media,
                had_images,
                vision_feature_lease,
                sharded_kv_active: false,
                priority,
                failure_bundle: None,
            });
        }
        Ok(lives)
    }

    /// Lease one wave's admission pages from the pool and compose its page
    /// tables. Runs after the admission plan fixed every lane's restore, so a
    /// demoted hit asks for its whole window rather than the suffix a hit would
    /// have needed.
    ///
    /// The batch chat path is growable: each lane reserves the prompt plus one
    /// answer page (`pooled_admission_pages`), and a pooled decode step grows
    /// the rest at page boundaries. Idle cached prefixes are reclaimed first;
    /// only when they cannot fund the quantum does the whole cohort fall back
    /// to the prompt floor, and only a prompt that cannot be backed is refused.
    pub(crate) fn lease_pooled_wave(&mut self, lives: &mut [Live]) -> Result<()> {
        let page_tokens = self.page_tokens;
        let lane_pages = |lane: &Live, quantum: bool| {
            pooled_admission_pages(
                page_tokens,
                lane.ids.len(),
                lane.budget,
                lane.resume.prefix_len / page_tokens.max(1),
                quantum,
            )
        };
        let mut needs: Vec<usize> = lives.iter().map(|lane| lane_pages(lane, true)).collect();
        let wanted = needs.iter().fold(0usize, |sum, &n| sum.saturating_add(n));
        if self.kv_pool.as_ref().is_some_and(|pool| {
            pool.free_pages() < wanted
                || (pool.has_host_vmm_tier()
                    && !self.peer_block_cache.is_empty()
                    && pool.tier_stats().vram_free < wanted)
        }) {
            // Eager peer/idle-prefix reclamation is host work between the
            // admission plan and step 0; the boundary waits for it.
            self.note_plan_progress();
            self.ensure_live_kv_headroom(wanted);
            if wanted > self.kv_pool.as_ref().map_or(0, PagePool::free_pages) {
                let floor: Vec<usize> = lives.iter().map(|lane| lane_pages(lane, false)).collect();
                let floor_total = floor.iter().fold(0usize, |sum, &n| sum.saturating_add(n));
                if floor_total <= self.kv_pool.as_ref().map_or(0, PagePool::free_pages) {
                    needs = floor;
                }
            }
        }
        let pool = self.kv_pool.as_ref().expect("pooled admission");
        let leases = pool.lease_wave(&needs).map_err(anyhow::Error::new)?;
        debug_assert_eq!(
            leases.len(),
            lives.len(),
            "lease_wave returns exactly one lease per admitted lane"
        );
        for (lane, mut lease) in lives.iter_mut().zip(leases) {
            self.note_plan_progress();
            self.clear_lease_pages(&mut lease);
            let ids = lease.pages().iter().map(|page| *page as i32).collect();
            let admission = KvPoolAdmission { ids, lease };
            let (pages, lease) = self.compose_pool_pages(&lane.resume, admission)?;
            lane.pages = pages;
            lane.pool_lease = Some(lease);
        }
        Ok(())
    }
}

#[cfg(test)]
mod cold_pioneer_tests {
    use super::*;
    use crate::prefix_cache::StateArm;
    use crate::serve::tests::{store_pooled_entry, test_boot};

    fn chat_input_with_shared_head(
        ids: Vec<u32>,
        session_boundary: usize,
        shared_head: bool,
        exact_end_ok: bool,
        budget: i64,
    ) -> ChatInput {
        ChatInput {
            ids: Arc::new(ids),
            budget,
            eos: EosPolicy::default(),
            token_stops: Vec::new(),
            sampling: ember_core::stage::Sampling::default(),
            streaming: true,
            include_usage: false,
            include_timings: false,
            continuous_usage_stats: false,
            logprobs: None,
            grammar: None,
            packed_grammar: None,
            tool: false,
            native: None,
            reasoning_expected: false,
            images: Vec::new(),
            audio: None,
            media: crate::modality::MediaSpans::default(),
            session_boundary,
            own_session_boundary: session_boundary,
            replay_anchor: 0,
            structural_shared_boundary: 0,
            shared_head,
            exact_end_ok,
            test: TestControls::default(),
            cache_salt: None,
            prefix_requirement: PrefixRequirement::default(),
            n: 1,
        }
    }

    #[test]
    fn cold_shared_head_key_matches_cache_arm_compatibility_and_spec_only_boot() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp-ep");
        world.install_parallelism(contract).expect("install");

        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = 16;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.mtp = true;
        serving.dense_decode = false;
        serving.mtp_costs.cohort_mask_limit = 4;
        serving.kv_pool = Some(ember_core::PagePool::new(128));
        serving.prefix_boot = Some(test_boot(0x11, 16));
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: "restore1".to_string(),
                kind: crate::contract_stage::kind::RESTORE,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });

        // Without an MTP catalog, `!dense_decode` is NOT `speculative_only()`,
        // so cohorts past `cohort_mask_limit = 4` do not claim a speculative arm.
        assert!(!serving.speculative_only());
        assert!(!serving.requires_spec_checkpoint(64, false, false));

        // Speculative-only boot (`!dense_decode && mtp_catalog.is_some()`)
        // requires a speculative checkpoint even when cohort exceeds
        // `cohort_mask_limit = 4`.
        serving.mtp_catalog = Some(
            crate::serve::sim4::SimWideSpec::rehearsal()
                .catalogue
                .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits),
        );
        assert!(serving.speculative_only());
        assert!(serving.requires_spec_checkpoint(1, false, false));
        assert!(serving.requires_spec_checkpoint(4, false, false));
        assert!(serving.requires_spec_checkpoint(5, false, false));
        assert!(serving.requires_spec_checkpoint(64, false, false));
        assert!(!serving.requires_spec_checkpoint(64, true, false));

        let head: Vec<u32> = (10..10 + 128).collect();
        let mut prompt = head.clone();
        prompt.extend(1000..1000 + 80);
        let input = chat_input_with_shared_head(prompt, 128, true, false, 4);

        // Cold: returns Some(SharedHeadKey) for boundary 128.
        let key = serving
            .cold_shared_head_key(&input, 64)
            .expect("cold shared head must return key");
        assert_eq!(key.boundary, 128);

        // Resident Dense entry does NOT satisfy a speculative-only boot.
        let _dense_lease =
            store_pooled_entry(&mut serving, head.clone(), 10, 128, 8, StateArm::Dense);
        assert!(
            serving.cold_shared_head_key(&input, 64).is_some(),
            "dense entry cannot satisfy speculative-only reader at cohort 64"
        );

        // Resident Speculative entry satisfies BOTH speculative-only (`!dense_decode`)
        // AND mixed (`dense_decode == true`, `cohort > 4`) boots, matching `cache.rs:1292`.
        serving.cached.clear();
        let _spec_lease = store_pooled_entry(&mut serving, head, 11, 128, 8, StateArm::Speculative);
        assert!(
            serving.cold_shared_head_key(&input, 1).is_none(),
            "resident speculative shared head must not gate cohort 1"
        );
        assert!(
            serving.cold_shared_head_key(&input, 64).is_none(),
            "resident speculative shared head must not gate cohort 64 on !dense_decode"
        );

        serving.dense_decode = true;
        assert!(!serving.requires_spec_checkpoint(64, false, false));
        assert!(
            serving.cold_shared_head_key(&input, 64).is_none(),
            "resident speculative shared head must also satisfy dense-arm cohort > 4"
        );
    }

    #[test]
    fn cold_shared_head_budget_one_without_exact_end_checkpoints_session_boundary() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.page_tokens = 128;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.kv_pool = Some(ember_core::PagePool::new(128));
        for (name, kind) in [
            ("restore1", crate::contract_stage::kind::RESTORE),
            ("resume1", crate::contract_stage::kind::RESUME),
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
        assert!(serving.continue_allowed());

        // Cold `shared_head=true`, `exact_end_ok=false`, `budget=1`, `session_boundary=1280`,
        // `prompt_len=2281` (dogfood2 aider-bench-A9/A10/A11 shape):
        // - `cold_shared_head` is true,
        // - `exact_end_ok` and `cold_reply_head` stay false (no false render evidence),
        // - `prefix_exact_for_budget` withholds `Continue` so `mtp_store_boundary`
        //   checkpoints `1280` instead of private `2281`.
        let cold_shared = serving.is_cold_shared_head(true, 1280, 0);
        let exact_end = serving.keeps_exact_end(false, true, 1280, 0);
        // Pioneer without render evidence (`input.exact_end_ok == false`):
        // `cold_reply_head` stays false (must not spoof reply-continuable evidence),
        // while `cold_shared_head` is true and still forces exact-prefix preservation.
        let cold_reply_head = false;
        assert!(cold_shared);
        assert!(!exact_end);
        assert!(!cold_reply_head);
        let exact = serving.prefix_exact_for_budget(exact_end, 1, cold_reply_head || cold_shared);
        assert_eq!(exact, PrefixExact::ResumeUnaligned);
        assert_eq!(serving.mtp_store_boundary(2281, 1280, 0, exact), 1280);

        // Once the 1280 head is resident (`prefix_len == 1280`), a `budget=1`
        // continuation checkpoints its own exact prompt end `2281`.
        let warm_shared = serving.is_cold_shared_head(true, 1280, 1280);
        assert!(!warm_shared);
        let warm_exact = serving.prefix_exact_for_budget(false, 1, warm_shared);
        assert_eq!(warm_exact, PrefixExact::Continue);
        assert_eq!(
            serving.mtp_store_boundary(2281, 1280, 1280, warm_exact),
            2281
        );

        // Non-shared-head `budget=1` scout still checkpoints exact end directly.
        let non_shared = serving.is_cold_shared_head(false, 1280, 0);
        assert!(!non_shared);
        let scout_exact = serving.prefix_exact_for_budget(false, 1, non_shared);
        assert_eq!(scout_exact, PrefixExact::Continue);
        assert_eq!(serving.mtp_store_boundary(2281, 1280, 0, scout_exact), 2281);
    }

    #[test]
    fn admit_and_prepare_mtp_lane_wire_cold_shared_head_budget_one_to_session_boundary() {
        use crate::contract_stage::kind;

        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.page_tokens = 128;
        serving.contracts.model.cache.page_tokens = 128;
        serving.contract = true;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving.max_batch = 4;
        serving.slot_lo = 1;
        serving.slot_hi = 16;
        serving.snapshot_row_lo = 1;
        serving.state_block_rows = 1;
        serving.kv_pool = Some(ember_core::PagePool::new(128));
        serving.prefix_boot = Some(test_boot(0x22, 128));
        serving.mtp_catalog = Some(
            crate::serve::sim4::SimWideSpec::rehearsal()
                .catalogue
                .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits),
        );
        for (name, kind) in [
            ("init1", kind::INIT),
            ("prefill256", kind::PREFILL),
            ("prefill512", kind::PREFILL),
            ("prefill1024", kind::PREFILL),
            ("prefill2048", kind::PREFILL),
            ("decode1", kind::DECODE),
            ("snapshot1", kind::SNAPSHOT),
            ("restore1", kind::RESTORE),
            ("resume1", kind::RESUME),
            ("speculative1x1", kind::SPECULATIVE),
        ] {
            if !serving
                .contracts
                .model
                .graphs
                .iter()
                .any(|g| g.name == name)
            {
                serving
                    .contracts
                    .model
                    .graphs
                    .push(ember_core::GraphContract {
                        name: name.to_string(),
                        kind,
                        state_rows_per_request: 1,
                        draft_cursor_lag: None,
                        pending_token: None,
                        inputs: Vec::new(),
                    });
            }
        }
        assert!(serving.continue_allowed());

        // End-to-end admission -> `Live` -> `prepare_mtp_lane` wiring test:
        // reverting `Live.cold_shared_head` at admission (`admit.rs:768-773`)
        // or the `cold_shared_head` threading in `mtp.rs:1834-1841` checkpoints
        // private prompt end 2281 instead of 1280 and fails here.
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let prompt: Vec<u32> = (0..2281u32).collect();
        let prepared = PreparedBatchJoin {
            conn,
            lane: BatchLane {
                input: chat_input_with_shared_head(prompt, 1280, true, false, 1),
                session: Some("aider-bench-A9".to_string()),
                req: std::sync::Arc::new(
                    serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                ),
                reply: LaneReply::Chat,
                stamp: RequestStamp { fixed: None },
                precomputed_local_chain: None,
                precomputed_dm_chain: None,
            },
            internal_self_test_lane: false,
            enqueued_at: Some(std::time::Instant::now()),
        };
        let mut live = match serving
            .admit_prepared_inner(prepared, 0, &mut [], true, false)
            .expect("admit_prepared_inner")
        {
            PreparedInnerOutcome::Lane(lane) => lane,
            other => panic!(
                "expected admitted Lane, got {:?}",
                std::mem::discriminant(&other)
            ),
        };
        assert!(
            live.cold_shared_head,
            "cold shared-head admission must set live.cold_shared_head"
        );
        assert!(
            !live.cold_reply_head,
            "pioneer without render evidence must keep cold_reply_head false"
        );
        assert!(!live.exact_end_ok);
        assert_eq!(live.budget, 1);
        assert_eq!(live.resume.prefix_len, 0);

        let resume = live.resume;
        serving
            .prepare_mtp_lane(&mut live, resume, 1)
            .expect("prepare_mtp_lane");
        let staged = live.mtp_prefill.as_ref().expect("staged mtp_prefill");
        let snap_boundaries: Vec<usize> =
            staged.reports.iter().filter_map(|r| r.boundary).collect();
        assert_eq!(
            snap_boundaries,
            vec![1280],
            "cold shared-head budget=1 pioneer must stage snapshot at session_boundary=1280, not 2281"
        );

        // Single-path / dense `plan_ladder_cached` honors `cold_shared_head` the
        // same way: cold shared head splits at 1280, while non-shared scout
        // checkpoints exact prompt end 2281.
        let miss = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: -1,
            snapshot_slot: 1,
            generation: 1,
            page_base: 0,
        };
        let (cold_names, cold_windows) = serving
            .plan_ladder_cached(
                2281,
                1,
                &miss,
                &[],
                None,
                false,
                true,
                1280,
                false,
                true,
                false,
                true,
            )
            .expect("cold shared-head dense ladder");
        let cold_snap_pos = cold_names
            .iter()
            .position(|n| n.starts_with("snapshot"))
            .expect("cold ladder must schedule a snapshot");
        let cold_prefix_before_snap: usize = cold_windows[..cold_snap_pos]
            .iter()
            .flatten()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(0);
        assert_eq!(
            cold_prefix_before_snap, 1280,
            "cold shared-head budget=1 dense ladder must checkpoint session_boundary=1280: {cold_names:?}"
        );

        let (scout_names, scout_windows) = serving
            .plan_ladder_cached(
                2281,
                1,
                &miss,
                &[],
                None,
                false,
                true,
                1280,
                false,
                false,
                false,
                true,
            )
            .expect("non-shared scout dense ladder");
        let scout_snap_pos = scout_names
            .iter()
            .position(|n| n.starts_with("snapshot"))
            .expect("scout ladder must schedule a snapshot");
        let scout_prefix_before_snap: usize = scout_windows[..scout_snap_pos]
            .iter()
            .flatten()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(0);
        assert_eq!(
            scout_prefix_before_snap, 2281,
            "non-shared budget=1 dense ladder checkpoints exact end 2281: {scout_names:?}"
        );

        // Non-cached `plan_ladder` must agree with `plan_ladder_cached` for
        // both `cold_shared_head = true` and `false` at `budget == 1`.
        let (uncached_cold_names, uncached_cold_windows) = serving
            .plan_ladder(
                2281,
                1,
                &miss,
                &[],
                None,
                false,
                true,
                1280,
                false,
                true,
                false,
                true,
            )
            .expect("uncached cold shared-head dense ladder");
        assert_eq!(uncached_cold_names, cold_names);
        assert_eq!(uncached_cold_windows, cold_windows);
        let (uncached_scout_names, uncached_scout_windows) = serving
            .plan_ladder(
                2281,
                1,
                &miss,
                &[],
                None,
                false,
                true,
                1280,
                false,
                false,
                false,
                true,
            )
            .expect("uncached non-shared scout dense ladder");
        assert_eq!(uncached_scout_names, scout_names);
        assert_eq!(uncached_scout_windows, scout_windows);
    }

    #[test]
    fn cold_shared_head_key_uses_whole_page_floor_before_replay_anchor_on_cold_miss() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp-ep");
        world.install_parallelism(contract).expect("install");

        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = 128;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.kv_pool = Some(ember_core::PagePool::new(256));
        serving.prefix_boot = Some(test_boot(0x22, 128));
        for (name, kind) in [
            ("restore1", crate::contract_stage::kind::RESTORE),
            ("resume1", crate::contract_stage::kind::RESUME),
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
        assert!(serving.continue_allowed());

        // Cold Aider primer (`session_boundary = 1,408`, `replay_anchor = 1,424`,
        // `prompt_len = 1,425`): must coalesce on whole-page `1,408` first, then
        // step to `1,424` once `1,408` is resident, then `1,425` once `1,424` is
        // resident, then `None` once `1,425` is resident.
        let primer: Vec<u32> = (1_000..2_425).collect();
        let mut primer_input = chat_input_with_shared_head(primer.clone(), 1_408, false, false, 16);
        primer_input.replay_anchor = 1_424;

        let k_cold = serving
            .cold_shared_head_key(&primer_input, 1)
            .expect("cold primer pioneer key");
        assert_eq!(k_cold.boundary, 1_408);

        let _lease_1408 = store_pooled_entry(
            &mut serving,
            primer[..1_408].to_vec(),
            10,
            1_408,
            11,
            StateArm::Dense,
        );
        let k_anchor = serving
            .cold_shared_head_key(&primer_input, 1)
            .expect("warm primer promotes pioneer key to replay_anchor");
        assert_eq!(k_anchor.boundary, 1_424);

        let _lease_1424 = store_pooled_entry(
            &mut serving,
            primer[..1_424].to_vec(),
            11,
            1_424,
            12,
            StateArm::Dense,
        );
        let k_exact = serving
            .cold_shared_head_key(&primer_input, 1)
            .expect("resident replay_anchor promotes pioneer key to prompt_len");
        assert_eq!(k_exact.boundary, 1_425);

        let _lease_1425 =
            store_pooled_entry(&mut serving, primer.clone(), 12, 1_425, 12, StateArm::Dense);
        assert!(
            serving.cold_shared_head_key(&primer_input, 1).is_none(),
            "resident prompt_len needs no pioneer gate"
        );

        // Cold sub-page prompt (`session_boundary == 0`, `replay_anchor = 79`,
        // `prompt_len = 80`): coalesces directly on `79`.
        let short: Vec<u32> = (50_000..50_080).collect();
        let mut short_input = chat_input_with_shared_head(short, 0, false, false, 64);
        short_input.replay_anchor = 79;
        let k_short = serving
            .cold_shared_head_key(&short_input, 1)
            .expect("cold sub-page prompt pioneer key");
        assert_eq!(k_short.boundary, 79);
    }

    #[test]
    fn cold_shared_head_key_with_chain_matches_raw_scan_across_hits_and_divergences() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp-ep");
        world.install_parallelism(contract).expect("install");

        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = 128;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.kv_pool = Some(ember_core::PagePool::new(256));
        let boot = test_boot(0x33, 128);
        serving.prefix_boot = Some(boot.clone());
        for (name, kind) in [
            ("restore1", crate::contract_stage::kind::RESTORE),
            ("resume1", crate::contract_stage::kind::RESUME),
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }

        let prompt: Vec<u32> = (10_000..10_531).collect(); // 4 full pages + 19 tail tokens
        let render = prefix_render(false, &serving.render);
        let domain = boot.key_with_salt(Vec::new(), render, None).domain_digest();

        // Store resident prefix covering `[0..512]` (4 full pages) with its `BlockChain`.
        let _lease = store_pooled_entry(
            &mut serving,
            prompt[..512].to_vec(),
            10,
            512,
            4,
            StateArm::Dense,
        );
        serving.cached[0].chain = Some(std::sync::Arc::new(crate::session_cache::BlockChain::new(
            128,
            domain,
            &prompt[..512],
        )));

        let mut hit_input = chat_input_with_shared_head(prompt.clone(), 512, false, false, 16);
        hit_input.replay_anchor = 530;
        let hit_chain =
            std::sync::Arc::new(crate::session_cache::BlockChain::new(128, domain, &prompt));
        assert_eq!(
            serving.cold_shared_head_key_with_chain(&hit_input, 1, Some(&hit_chain)),
            serving.cold_shared_head_key(&hit_input, 1),
            "whole-block hit must match raw scan identically"
        );

        // Diverging prompt that shares token[0], token[mid], AND token[511] (last)
        // with the cached entry, differing only in block 0 interior token[10]:
        // cumulative BlockChain hash must reject cleanly without false hit.
        let mut diverging = prompt.clone();
        diverging[10] ^= 0x55AA;
        let mut div_input = chat_input_with_shared_head(diverging.clone(), 512, false, false, 16);
        div_input.replay_anchor = 530;
        let div_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            128, domain, &diverging,
        ));
        let k_div_chain = serving
            .cold_shared_head_key_with_chain(&div_input, 1, Some(&div_chain))
            .expect("diverging prompt must stay cold at 512");
        let k_div_raw = serving
            .cold_shared_head_key(&div_input, 1)
            .expect("raw diverging prompt must stay cold at 512");
        assert_eq!(k_div_chain, k_div_raw);
        assert_eq!(k_div_chain.boundary, 512);

        // Wrong-domain precomputed chain must fail closed to raw scan.
        let wrong_domain_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            128, [0xFF; 32], &prompt,
        ));
        assert_eq!(
            serving.cold_shared_head_key_with_chain(&hit_input, 1, Some(&wrong_domain_chain)),
            serving.cold_shared_head_key(&hit_input, 1)
        );

        // Sync `resident_chain_index` and verify bit-identical results across
        // O(1) exact-block hit, O(1) `span > max_span` miss, diverging block,
        // and wrong-domain chain fallback.
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, 128);
        assert_eq!(
            serving.cold_shared_head_key_with_chain(&hit_input, 1, Some(&hit_chain)),
            serving.cold_shared_head_key(&hit_input, 1),
            "synced resident_chain_index hit must match raw scan identically"
        );
        assert_eq!(
            serving.cold_shared_head_key_with_chain(&div_input, 1, Some(&div_chain)),
            serving.cold_shared_head_key(&div_input, 1),
            "synced resident_chain_index divergence must match raw scan identically"
        );
        assert_eq!(
            serving.cold_shared_head_key_with_chain(&hit_input, 1, Some(&wrong_domain_chain)),
            serving.cold_shared_head_key(&hit_input, 1),
            "synced resident_chain_index wrong-domain fallback must match raw scan"
        );
    }

    /// Pre-launch `kv_pool_exhausted` in `admit_prepared_inner` runs before any
    /// GPU split snapshot touches the destination row, so an in-place reused
    /// prefix entry must stay healthy, unpinned, and reusable on retry instead
    /// of being poisoned and invalidated.
    #[test]
    fn admit_prepared_inner_kv_pool_exhausted_preserves_in_place_reused_prefix() {
        const PAGE: usize = 16;
        let mut serving = crate::serve::tests::pooled_hit_serving(PAGE, 8);
        let prefix: Vec<u32> = (0..64u32).collect();
        let _entry_tail = crate::serve::tests::store_pooled_entry(
            &mut serving,
            prefix,
            1,
            64,
            4,
            StateArm::Dense,
        );
        let pool = serving.kv_pool.clone().expect("kv pool");
        let drain = pool
            .lease(pool.free_pages())
            .expect("drain remaining pool pages");
        assert_eq!(pool.free_pages(), 0);

        let continuation: Vec<u32> = (0..96u32).collect();
        let make_prepared = || {
            let (conn, client) = crate::serve::tests::pair();
            let prepared = PreparedBatchJoin {
                conn,
                lane: BatchLane {
                    input: chat_input_with_shared_head(continuation.clone(), 0, false, false, 8),
                    session: None,
                    req: std::sync::Arc::new(
                        serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                    ),
                    reply: LaneReply::Chat,
                    stamp: RequestStamp { fixed: None },
                    precomputed_local_chain: None,
                    precomputed_dm_chain: None,
                },
                internal_self_test_lane: false,
                enqueued_at: Some(std::time::Instant::now()),
            };
            (prepared, client)
        };

        let (prepared, client) = make_prepared();
        match serving
            .admit_prepared_inner(prepared, 0, &mut [], true, false)
            .expect("kv_pool_exhausted returns typed Refused")
        {
            PreparedInnerOutcome::Refused { .. } => {}
            other => panic!(
                "expected Refused on kv_pool_exhausted, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
        let reply = crate::serve::tests::read_reply(client);
        assert!(
            reply.contains("503") && reply.contains("kv_pool_exhausted"),
            "unexpected reply: {reply}"
        );
        assert_eq!(serving.cached.len(), 1, "healthy cached entry must survive");
        assert!(!serving.cached[0].poisoned);
        assert!(!serving.cached[0].in_use);
        assert!(!serving.cached[0].row_reuse_inflight);
        assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
        assert_eq!(serving.prefix_hook.metrics().invalidations, 0);
        assert_eq!(serving.prefix_hook.open_tickets(), 0);
        assert!(serving.reserved_snapshots.is_empty());

        // Once pool pages free up, retrying the same continuation hits the
        // preserved prefix entry instead of suffering a cold prefill.
        drop(drain);
        let (retry_prepared, _retry_client) = make_prepared();
        let lane = match serving
            .admit_prepared_inner(retry_prepared, 0, &mut [], true, false)
            .expect("retry admits cleanly")
        {
            PreparedInnerOutcome::Lane(lane) => lane,
            other => panic!(
                "expected Lane after pool freed, got {:?}",
                std::mem::discriminant(&other)
            ),
        };
        assert_eq!(lane.resume.prefix_len, 64);
        assert_eq!(lane.resume.prefix_slot, 1);
    }

    /// Pre-launch `build_admission_mask_lane` failure in `admit_prepared_inner`
    /// must abandon the prefix admission cleanly (no leaked open ticket,
    /// reader pin, or `reserved_snapshots`) and preserve an untouched in-place
    /// reused cached entry.
    #[test]
    fn admit_prepared_inner_mask_build_failure_releases_prefix_and_preserves_reused_entry() {
        const PAGE: usize = 16;
        let mut serving = crate::serve::tests::pooled_hit_serving(PAGE, 16);
        serving.eos = vec![1];
        let words = serving.tokenizer.id_bound().div_ceil(32).max(1);
        let layout = crate::packed_mask_contract::Layout {
            batch: 4,
            depth: 7,
            width: 8,
            words,
            drafts_va: 1024,
            mask_va: 4096,
        };
        serving.packed_masks = Some(
            crate::serve::mtp::packed_mask::PackedMasks::new(
                layout,
                std::sync::Arc::clone(&serving.tokenizer),
            )
            .expect("packed masks"),
        );
        let prefix: Vec<u32> = (0..64u32).collect();
        let _entry_tail = crate::serve::tests::store_pooled_entry(
            &mut serving,
            prefix,
            1,
            64,
            4,
            StateArm::Dense,
        );
        let engine = ember_core::grammar::GrammarEngine::from_tokenizer(
            &serving.tokenizer,
            &serving.eos,
            words,
        )
        .expect("grammar engine");
        // Advance `{"const": 1}` to completion so `MaskLane::new_structured`
        // fails deterministically at admission (`is_complete_initial`).
        let mut exhausted = engine
            .request(serde_json::json!({"const": 1}))
            .expect("schema compiles");
        for id in serving.tokenizer.encode("1").expect("encode 1") {
            exhausted.consume(id).expect("consume 1");
        }
        assert!(exhausted.is_complete());

        let continuation: Vec<u32> = (0..96u32).collect();
        let mut input = chat_input_with_shared_head(continuation, 0, false, false, 8);
        input.packed_grammar = Some(exhausted);
        let (conn, _client) = crate::serve::tests::pair();
        let prepared = PreparedBatchJoin {
            conn,
            lane: BatchLane {
                input,
                session: None,
                req: std::sync::Arc::new(
                    serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                ),
                reply: LaneReply::Chat,
                stamp: RequestStamp { fixed: None },
                precomputed_local_chain: None,
                precomputed_dm_chain: None,
            },
            internal_self_test_lane: false,
            enqueued_at: Some(std::time::Instant::now()),
        };

        assert!(
            serving
                .admit_prepared_inner(prepared, 0, &mut [], true, false)
                .is_err(),
            "unsatisfiable packed_grammar must fail build_admission_mask_lane"
        );
        assert_eq!(
            serving.prefix_hook.open_tickets(),
            0,
            "failed mask build must not leak the admitted prefix ticket"
        );
        assert!(serving.reserved_snapshots.is_empty());
        assert_eq!(serving.cached.len(), 1);
        assert!(!serving.cached[0].poisoned);
        assert!(!serving.cached[0].in_use);
        assert!(!serving.cached[0].row_reuse_inflight);
        assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
        assert_eq!(serving.prefix_hook.metrics().invalidations, 0);
    }

    /// Pre-launch `build_admission_mask_lane` failure in `admit_wave_with_defer`
    /// must preserve an untouched in-place reused entry AND, when the failing
    /// lane has a deferred host restore (`HOST_RETURN_PENDING_SLOT`), abort only
    /// that lane's pending restore rather than calling `host_restore_abort_all`
    /// and clobbering already-admitted sibling lanes.
    #[test]
    fn admit_wave_mask_build_failure_preserves_reused_entry_and_sibling_host_restore() {
        const PAGE: usize = 16;
        let mut serving = crate::serve::tests::pooled_hit_serving(PAGE, 32);
        serving.eos = vec![1];
        let words = serving.tokenizer.id_bound().div_ceil(32).max(1);
        let layout = crate::packed_mask_contract::Layout {
            batch: 4,
            depth: 7,
            width: 8,
            words,
            drafts_va: 1024,
            mask_va: 4096,
        };
        serving.packed_masks = Some(
            crate::serve::mtp::packed_mask::PackedMasks::new(
                layout,
                std::sync::Arc::clone(&serving.tokenizer),
            )
            .expect("packed masks"),
        );
        let engine = ember_core::grammar::GrammarEngine::from_tokenizer(
            &serving.tokenizer,
            &serving.eos,
            words,
        )
        .expect("grammar engine");
        let one_ids = serving.tokenizer.encode("1").expect("encode 1");
        let make_exhausted = || {
            let mut req = engine
                .request(serde_json::json!({"const": 1}))
                .expect("schema compiles");
            for &id in &one_ids {
                req.consume(id).expect("consume 1");
            }
            assert!(req.is_complete());
            req
        };

        // Part A: in-place reused resident prefix survives wave mask-build failure.
        let prefix: Vec<u32> = (0..64u32).collect();
        let _entry_tail = crate::serve::tests::store_pooled_entry(
            &mut serving,
            prefix,
            1,
            64,
            4,
            StateArm::Dense,
        );
        let mut bad_input = chat_input_with_shared_head((0..96u32).collect(), 0, false, false, 8);
        bad_input.packed_grammar = Some(make_exhausted());
        let (conn, _client) = crate::serve::tests::pair();
        let candidate = WaveCandidate {
            stamp: RequestStamp { fixed: None },
            session: None,
            conn,
            req: std::sync::Arc::new(
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
            ),
            reply: LaneReply::Chat,
            input: bad_input,
            ownership: PrefixOwnership::Batch {
                lane: 0,
                max_batch: 4,
                page_rebinding_measured: true,
            },
            page_base: 0,
            enqueued_at: std::time::Instant::now(),
        };
        assert!(serving
            .admit_wave_with_defer(vec![candidate], false)
            .is_err());
        assert_eq!(serving.cached.len(), 1);
        assert!(!serving.cached[0].poisoned);
        assert!(!serving.cached[0].in_use);
        assert!(!serving.cached[0].row_reuse_inflight);
        assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
        assert_eq!(serving.prefix_hook.open_tickets(), 0);
        assert!(serving.reserved_snapshots.is_empty());

        // Part B: lane 0 holds a deferred host restore (`HOST_RETURN_PENDING_SLOT`),
        // and lane 1 also hits a deferred host restore then fails mask build.
        // Only lane 1's pending ticket may abort; lane 0's must stay intact.
        let boot = serving.prefix_boot.clone().expect("prefix boot");
        let p0: Vec<u32> = (1000..1064u32).collect();
        let p1: Vec<u32> = (2000..2064u32).collect();
        let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
        let meta = |toks: &[u32], origin: [u8; 32]| {
            let pages = toks.len() / PAGE;
            CachedPrefix {
                key: boot.key(toks.to_vec(), prefix_render(false, &serving.render)),
                slot: 0,
                page_base: 0,
                pages: Vec::new(),
                lease: None,
                stored_pages: pages,
                page_count: pages,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: Some(origin),
                seq: 1,
                last_used: 1,
                last_active_ms: 0,
                arm: StateArm::Dense,
                chain: None,
                link: Some(ChainLink {
                    parent: None,
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                }),
                writer: Some((1, 1)),
            }
        };
        let id0 = tier.test_insert(
            [0xA1; 32],
            meta(&p0, [0xA1; 32]),
            crate::session::host_transfer::HostImage::test_payload(
                vec![0u8; 3],
                vec![1],
                PAGE as u32,
                1,
            )
            .expect("img0"),
        );
        let id1 = tier.test_insert(
            [0xB2; 32],
            meta(&p1, [0xB2; 32]),
            crate::session::host_transfer::HostImage::test_payload(
                vec![0u8; 3],
                vec![1],
                PAGE as u32,
                1,
            )
            .expect("img1"),
        );
        serving.host_tier = tier;
        // Seed lane 0's pending ticket directly and leave p1 parked so
        // admitting lane 1 with `defer_host_restore = true` creates a queued
        // `HOST_RETURN_PENDING_SLOT` restore at lane_slot = 1, then fails mask build.
        serving.test_seed_queued_host_restore(id0, 0);
        assert!(id1 != id0);
        assert!(serving.host_restore_pending_for(0).is_some());

        let (c0, _cl0) = crate::serve::tests::pair();
        let (c1, _cl1) = crate::serve::tests::pair();
        let cand0 = WaveCandidate {
            stamp: RequestStamp { fixed: None },
            session: None,
            conn: c0,
            req: std::sync::Arc::new(serde_json::json!({})),
            reply: LaneReply::Chat,
            input: chat_input_with_shared_head((3000..3096u32).collect(), 0, false, false, 8),
            ownership: PrefixOwnership::Batch {
                lane: 0,
                max_batch: 4,
                page_rebinding_measured: true,
            },
            page_base: 0,
            enqueued_at: std::time::Instant::now(),
        };
        let mut bad_host_input =
            chat_input_with_shared_head((2000..2096u32).collect(), 0, false, false, 8);
        bad_host_input.packed_grammar = Some(make_exhausted());
        let cand1 = WaveCandidate {
            stamp: RequestStamp { fixed: None },
            session: None,
            conn: c1,
            req: std::sync::Arc::new(serde_json::json!({})),
            reply: LaneReply::Chat,
            input: bad_host_input,
            ownership: PrefixOwnership::Batch {
                lane: 1,
                max_batch: 4,
                page_rebinding_measured: true,
            },
            page_base: 0,
            enqueued_at: std::time::Instant::now(),
        };
        let err = match serving.admit_wave_with_defer(vec![cand0, cand1], true) {
            Ok(_) => panic!("lane 1 mask build must fail"),
            Err(err) => err,
        };
        assert_eq!(err.lives.len(), 1, "lane 0 was already admitted");
        assert!(
            serving.host_restore_pending_for(0).is_some(),
            "lane 1 prelaunch abandon must not abort lane 0's pending host restore"
        );
        assert!(
            serving.host_restore_pending_for(1).is_none(),
            "lane 1's own pending host restore must be rolled back"
        );
        assert_eq!(
            serving.host_tier.test_pending_count(),
            1,
            "only lane 0's pending host restore should remain after lane 1 rolls back"
        );
        for lane in err.lives {
            serving.prefix_abandon_lane(
                lane.slot,
                lane.prefix_ticket,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        }
        serving.host_restore_abort_for(0);
    }
}
