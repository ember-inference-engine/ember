//! `Serving`'s wave and lane admission; moved out of `serve.rs` unchanged (wave 2).
use super::*;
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
        Ok(
            match self.admit_one_attempt(
                stream,
                method,
                path,
                body,
                headers,
                slot,
                lives,
                RefusalReply::Sent,
                allow_hit,
                false,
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
        let BatchLane {
            input,
            session,
            req,
            reply,
            stamp,
        } = lane;
        let protocol = reply.protocol();
        // A request carrying a cache bypass or a forced dense arm is served by
        // the single-request path: a lane owns a sidecar and stores through the
        // lane finalizer, which the test switches do not reach. `handle` answers
        // the same body with the same request fields and honours them there.
        if input.test.needs_single_path() {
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
        if !input.images.is_empty() || input.audio.is_some() {
            conn.disown();
            return Ok(AdmissionAttempt::Deferred((
                conn.stream,
                method.to_string(),
                path.to_string(),
                body.to_vec(),
                headers.to_string(),
            )));
        }
        if reject_mixed_settings(
            &mut conn,
            &mut self.metrics,
            protocol,
            lives,
            &input,
            self.decode_shared_sampling,
        ) {
            return Ok(AdmissionAttempt::Refused { conn });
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
            return Ok(AdmissionAttempt::Refused { conn });
        }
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
                    conn.disown();
                    return Ok(AdmissionAttempt::Wait((
                        conn.stream,
                        method.to_string(),
                        path.to_string(),
                        body.to_vec(),
                        headers.to_string(),
                    )));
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
                    return Ok(AdmissionAttempt::Refused { conn });
                }
            }
        }
        let ownership = PrefixOwnership::Batch {
            lane: slot,
            max_batch: self.max_batch,
            page_rebinding_measured: true,
        };
        self.host_restore_defer = defer_host_restore;
        let admission = self.prefix_admit_with_cohort_arm(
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
            lives.len() + 1,
            // The catalog's speculative sampler cannot run this request's
            // sampling words, and a generation-logprob request must write its
            // rows through the dense launches; either fact makes this lane's
            // prefill the dense arm, so a dense-staged checkpoint is its own
            // arm.
            self.prefills_dense(input.logprobs.is_some(), &input.sampling),
        );
        self.host_restore_defer = false;
        let admission = match admission {
            Ok(admission) => admission,
            Err(PrefixNoRow) => {
                reply_capacity_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    "no snapshot row is currently available; retry after active requests finish",
                    "snapshot_capacity",
                );
                return Ok(AdmissionAttempt::Refused { conn });
            }
        };
        let mut resume = admission.resume;
        let prefix_ticket = admission.ticket;
        let prefix_view = admission.view;
        // A deferred host return has no resident source entry and no suffix
        // lease yet. Its image, destination pages and row live exclusively in
        // the host tier until the all-ready step plan promotes it; taking a
        // lease here would hold pool pages across the wait for no consumer.
        let host_pending = resume.prefix_slot == HOST_RETURN_PENDING_SLOT;
        let restored = resume.prefix_len / self.page_tokens.max(1);
        // The batch chat path grows its page table at decode boundaries
        // (`grow_decode_pages`), so it reserves only the prompt plus one page.
        // Idle stored prefixes are reclaimed before a tight pool refuses it;
        // the growth helper then funds the quantum or falls back to the prompt.
        if self.kv_pool.is_some() && !host_pending {
            let want = pooled_admission_pages(
                self.page_tokens,
                input.ids.len(),
                input.budget.max(1) as u32,
                restored,
                true,
            );
            if self
                .kv_pool
                .as_ref()
                .is_some_and(|pool| pool.free_pages() < want)
            {
                self.evict_idle_prefixes_until(want);
            }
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
                    self.prefix_abandon(prefix_ticket, resume.prefix_slot, resume.snapshot_slot);
                    reject_kv_pool_exhausted(&mut conn, &mut self.metrics, protocol, &e);
                    return Ok(AdmissionAttempt::Refused { conn });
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
                    self.prefix_abandon(prefix_ticket, resume.prefix_slot, resume.snapshot_slot);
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
                    return Ok(AdmissionAttempt::Refused { conn });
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
                self.prefix_abandon(prefix_ticket, resume.prefix_slot, resume.snapshot_slot);
                crate::serve_log::log_request_rejected(format_args!("{e:#}"));
                reply_capacity_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    "the requested KV pages are still in use; retry after active requests finish",
                    "page_lease_busy",
                );
                return Ok(AdmissionAttempt::Refused { conn });
            }
        }
        let chunk = ChunkMeta::stamped(&self.model_id, &stamp);
        conn.bind_direct(&chunk.id);
        let native = input
            .native
            .map(|config| NativeStream::new(config, chunk.id.as_str()));
        let lanes_at_admission = active_lanes(&self.metrics);
        Ok(AdmissionAttempt::Lane(Live {
            sink: LaneSink::new(conn).at_slot(slot as i64),
            req,
            reply,
            stamp,
            ids: input.ids,
            budget: input.budget.max(1) as u32,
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
            reasoning_expected: input.reasoning_expected,
            logprob_answer_started: !input.reasoning_expected,
            streaming: input.streaming,
            sent: 0,
            publication: PublicationState::default(),
            gone: false,
            cache_boundary: resume.prefix_len,
            session_boundary: input.session_boundary,
            exact_end_ok: self.keeps_exact_end(
                input.exact_end_ok,
                input.shared_head,
                input.session_boundary,
                resume.prefix_len,
            ),
            resume,
            prefix_ticket,
            hit_refused: false,
            prefix_view,
            pages: pool_pages,
            pool_lease,
            prefix_tag: 0,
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
            generated: 0,
            prefill: None,
            per_request: RequestTiming {
                enqueued_at,
                cache_owner: admission.cache_owner,
                ..RequestTiming::default()
            },
            active: Some(ActiveRequests::enter(&self.metrics)),
            lanes_at_admission,
            session,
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
        while let Some(candidate) = pending.next() {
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
            let admission = match self.prefix_admit_with_cohort_arm(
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
                lives.len() + 1 + pending.len(),
                // A lane whose resolved sampling the catalog's speculative
                // sampler cannot run, or that asks for generation logprobs,
                // prefills dense; it is not a sidecar reader for the mask's
                // dense-checkpoint refusal.
                self.prefills_dense(
                    candidate.input.logprobs.is_some(),
                    &candidate.input.sampling,
                ),
            ) {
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
            if !pooled {
                let ceiling = self.lane_page_ceiling(lives.len());
                if let Err(error) = self.lease_admission(
                    &mut lives,
                    &candidate.input.ids,
                    budget,
                    &mut resume,
                    ceiling,
                ) {
                    self.prefix_abandon(prefix_ticket, resume.prefix_slot, resume.snapshot_slot);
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
            conn.bind_direct(&chunk.id);
            let native = input
                .native
                .map(|config| NativeStream::new(config, chunk.id.as_str()));
            lives.push(Live {
                sink: LaneSink::new(conn),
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
                reasoning_expected: input.reasoning_expected,
                logprob_answer_started: !input.reasoning_expected,
                streaming: input.streaming,
                sent: 0,
                publication: PublicationState::default(),
                gone: false,
                cache_boundary: resume.prefix_len,
                session_boundary: input.session_boundary,
                exact_end_ok: self.keeps_exact_end(
                    input.exact_end_ok,
                    input.shared_head,
                    input.session_boundary,
                    resume.prefix_len,
                ),
                resume,
                prefix_ticket,
                hit_refused: false,
                prefix_view,
                pages: Vec::new(),
                pool_lease: None,
                prefix_tag: 0,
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
                generated: 0,
                prefill: None,
                per_request: RequestTiming {
                    enqueued_at: Some(enqueued_at),
                    cache_owner: admission.cache_owner,
                    ..RequestTiming::default()
                },
                active: Some(ActiveRequests::enter(&self.metrics)),
                lanes_at_admission: u16::try_from(lives.len()).unwrap_or(u16::MAX),
                session,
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
        if wanted > self.kv_pool.as_ref().map_or(0, PagePool::free_pages) {
            // Eager idle-prefix eviction is host work between the admission
            // plan and step 0; the boundary waits for it.
            self.note_plan_progress();
            self.evict_idle_prefixes_until(wanted);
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
