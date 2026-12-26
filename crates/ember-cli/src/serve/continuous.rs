//! Pre-admit joins, `continuous_boundary`, joiner turns and the mid-wave settle; moved out of `serve.rs` unchanged (wave 0).
use super::*;
impl Serving {
    /// Do the next joining lane's admission work off the boundary.
    ///
    /// The caller has just finished a boundary and has slots that boundary did
    /// not hand out. One held job is prepared: parse, render, suffix tokenize,
    /// prefix match and block chain, validation, lease, `stage_batch`, the
    /// staged prefill ladder and its first rung's frame + H2D copy. The world
    /// admission board is not consulted here and the lane is not reported: it
    /// stays a proposal keyed by `(wave, lane)` until the next boundary names
    /// that key. A rank that did not prepare the same key (or whose proposal
    /// failed) does the synchronous admission at its own boundary, so the
    /// decision remains the board's.
    ///
    /// Only a pooled boot is prepared: a static-slice lane's page window is
    /// placed against the live set, and a proposal outside `lives` could
    /// overlap a later admission. Pool leases are disjoint by construction.
    pub(crate) fn pre_admit_next_join(
        &mut self,
        held: &mut std::collections::VecDeque<Job>,
        lives: &mut Vec<Live>,
        joining: &mut Vec<Live>,
        step: u64,
        admission: &crate::continuous::WorldAdmission,
    ) {
        if !self.join_preadmit
            || self.kv_pool.is_none()
            || self.mtp_catalog.is_some()
            || self.dense_inflight.is_some()
            || !self.prepared_joins.is_empty()
        {
            return;
        }
        let Some(position) = held.iter().position(|job| {
            job.request.is_some()
                && job.wave.is_some_and(|tag| {
                    admission.is_pending_join(crate::continuous::LaneKey::new(tag.id, tag.lane))
                })
        }) else {
            return;
        };
        let mut pool = std::mem::take(lives);
        pool.append(joining);
        let Some(slot) = free_slot_for_lanes(&pool, self.max_batch) else {
            *lives = pool;
            Self::split_joining(lives, joining);
            return;
        };
        let Job {
            stream,
            request,
            enqueued_at,
            wave,
            wave_checked: _,
            permit,
        } = held.remove(position).expect("position found");
        let mut continuation = permit.and_then(PendingPermit::into_read);
        let Some(request) = request else {
            // The selection filter requires a request; keep the lane vector
            // whole if that filter ever changes.
            debug_assert!(false, "a prepared job without a request");
            *lives = pool;
            Self::split_joining(lives, joining);
            return;
        };
        self.note_plan_progress();
        let fallback_stream = stream.try_clone().ok();
        let attempt = self.admit_one_attempt(
            stream,
            &request.0,
            &request.1,
            &request.2,
            &request.3,
            slot,
            &mut pool,
            RefusalReply::Deferred,
            true,
            self.host_pacing_armed,
            Some(enqueued_at),
        );
        let prepared_at = step;
        let prepared = match attempt {
            // A deferred return has no resident source entry yet, so there is
            // no ladder to stage off the boundary. Keep the ticket as the
            // proposal: the board may still name it, and the scheduler feeds
            // its slices between rounds while it waits.
            Ok(AdmissionAttempt::Lane(lane)) if lane.host_return_pending() => {
                Ok(PreparedOutcome::Lane(lane))
            }
            Ok(AdmissionAttempt::Lane(mut lane)) => {
                let cohort = pool.len() + 1;
                #[cfg(test)]
                let staged = if self.scripted.is_some() {
                    Ok(())
                } else {
                    self.stage_batch(std::slice::from_mut(&mut lane))
                        .and_then(|()| {
                            self.pre_admitting = true;
                            let staged = self.prefill_begin_with_cap(
                                &mut lane,
                                Some(self.admission_prefill_chunk),
                                cohort,
                            );
                            self.pre_admitting = false;
                            staged.map(|_| ())
                        })
                };
                #[cfg(not(test))]
                let staged = self
                    .stage_batch(std::slice::from_mut(&mut lane))
                    .and_then(|()| {
                        self.pre_admitting = true;
                        let staged = self.prefill_begin_with_cap(
                            &mut lane,
                            Some(self.admission_prefill_chunk),
                            cohort,
                        );
                        self.pre_admitting = false;
                        staged.map(|_| ())
                    });
                match staged {
                    Ok(()) => {
                        #[cfg(test)]
                        if self.scripted.is_some() && lane.prefill.is_none() && !lane.done {
                            lane.prefill = Some(Box::new(Self::scripted_prefill_ladder(&lane)));
                        }
                        if let Err(error) = self.prefill_prebuild_first(&mut lane) {
                            // Best effort: the launch rebuilds the frame; a
                            // failed speculative copy must not fail the join.
                            serve_err!(
                                "[  warn  ] Admission.  prepared join slot {} could not \
                                 prebuild its first rung: {error:#}",
                                lane.slot
                            );
                        }
                        Ok(PreparedOutcome::Lane(lane))
                    }
                    Err(error) => {
                        self.prefix_abandon_lane(
                            lane.slot,
                            lane.prefix_ticket.take(),
                            lane.resume.prefix_slot,
                            lane.resume.snapshot_slot,
                        );
                        self.release_lane_pages(&mut lane);
                        let stream = lane.sink.into_stream();
                        held.push_front(Job {
                            stream,
                            request: Some(request.clone()),
                            enqueued_at,
                            wave,
                            wave_checked: true,
                            permit: continuation.take().map(PendingPermit::retry),
                        });
                        serve_err!(
                            "[  warn  ] Admission.  prepared join could not stage: {error:#}"
                        );
                        Err(())
                    }
                }
            }
            Ok(AdmissionAttempt::Refused { conn }) => Ok(PreparedOutcome::Refused { conn }),
            Ok(AdmissionAttempt::Wait(row)) => Ok(PreparedOutcome::Wait(row.0)),
            Ok(AdmissionAttempt::Deferred(row)) => Ok(PreparedOutcome::Deferred(row)),
            Err(error) => {
                // The synchronous boundary will retry the same request.
                if let Some(stream) = fallback_stream {
                    let mut conn = NetConn::new_deferred(stream);
                    conn.discard_deferred();
                    let stream = conn.into_stream();
                    held.push_front(Job {
                        stream,
                        request: Some(request.clone()),
                        enqueued_at,
                        wave,
                        wave_checked: true,
                        permit: continuation.take().map(PendingPermit::retry),
                    });
                }
                serve_err!("[  warn  ] Admission.  prepared join failed: {error:#}");
                Err(())
            }
        };
        if let Ok(outcome) = prepared {
            let key = wave
                .map(|tag| crate::continuous::LaneKey::new(tag.id, tag.lane))
                .expect("a prepared join has a wave tag");
            self.prepared_joins.push(PreparedJoin {
                continuation,
                key,
                enqueued_at,
                wave,
                request,
                outcome,
                prepared_at,
            });
        }
        self.note_plan_progress();
        *lives = pool;
        Self::split_joining(lives, joining);
    }

    /// Return an uncommitted proposal to the held queue with its original
    /// request, releasing every reservation it still owns.
    pub(crate) fn prepared_join_into_job(&mut self, prepared: PreparedJoin) -> Job {
        let PreparedJoin {
            continuation,
            enqueued_at,
            wave,
            request,
            outcome,
            ..
        } = prepared;
        let stream = match outcome {
            PreparedOutcome::Lane(mut lane) => {
                self.prefix_abandon_lane(
                    lane.slot,
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                self.release_lane_pages(&mut lane);
                lane.sink.into_stream()
            }
            PreparedOutcome::Refused { conn } => {
                let mut conn = conn;
                conn.discard_deferred();
                conn.into_stream()
            }
            PreparedOutcome::Wait(stream) => stream,
            PreparedOutcome::Deferred(row) => row.0,
        };
        Job {
            stream,
            request: Some(request),
            enqueued_at,
            wave,
            wave_checked: true,
            permit: continuation.map(PendingPermit::retry),
        }
    }

    /// Hand the promoted cohort's held and prepared jobs back to the admission
    /// queue before the failed wave abandons its rows.
    ///
    /// `promoted` is [`crate::continuous::WorldAdmission::promote_pending_joins`]'s
    /// full initial set. A job of one of those waves is still the request the
    /// front wrote and has no answer yet; answering it with the failed wave's
    /// error is exactly the #998 defect. Its original wave tag and arrival
    /// stamp survive, so the next dispatch starts the cohort with the same
    /// wave id the front is waiting on. A prepared proposal is converted with
    /// [`Self::prepared_join_into_job`], which releases the tenant it staged
    /// (its prefix ticket, pages and first prefill rung) before requeueing.
    ///
    /// Every other held/prepared row stays for `abandon_wave_and_clear`.
    pub(crate) fn requeue_promoted(
        &mut self,
        held: &mut std::collections::VecDeque<Job>,
        promoted: &std::collections::BTreeSet<u64>,
        queue: &mut crate::admission::Queue<Job>,
    ) {
        if promoted.is_empty() {
            return;
        }
        let mut keep_held = std::collections::VecDeque::with_capacity(held.len());
        for job in std::mem::take(held) {
            if job.wave.is_some_and(|tag| promoted.contains(&tag.id)) {
                queue.push(job.enqueued_at, job);
            } else {
                keep_held.push_back(job);
            }
        }
        *held = keep_held;
        let mut keep_prepared = Vec::with_capacity(self.prepared_joins.len());
        for prepared in std::mem::take(&mut self.prepared_joins) {
            if promoted.contains(&prepared.key.wave) {
                let job = self.prepared_join_into_job(prepared);
                queue.push(job.enqueued_at, job);
            } else {
                keep_prepared.push(prepared);
            }
        }
        self.prepared_joins = keep_prepared;
    }

    /// Promote a failed continuous wave's unadopted join cohorts and hand their
    /// held and prepared jobs back to the admission queue.
    ///
    /// This is the rank-side half of #998 item 5. It runs before the wave's
    /// abort answers its rows, and only for a failure that does not abort the
    /// world: a world abort already poisons every waiter and will not dispatch
    /// the next initial. A shutdown is the operator's stop, not a wave
    /// failure: its rows get the typed shutdown answer.
    pub(crate) fn promote_failed_wave(
        &mut self,
        held: &mut std::collections::VecDeque<Job>,
        ctx: Option<&WaveAdmissionContext<'_>>,
        queue: &mut crate::admission::Queue<Job>,
        error: &anyhow::Error,
    ) {
        if shutdown::requested() || wave_error_aborts_world(error) {
            return;
        }
        let Some(ctx) = ctx else {
            return;
        };
        let promoted = ctx
            .admission
            .promote_pending_joins(crate::serve::WAVE_ENDED_JOIN_REASON);
        self.requeue_promoted(held, &promoted, queue);
    }

    /// Give up proposals the world has not named for several boundaries. The
    /// request returns to the held queue and the next boundary may admit it
    /// synchronously.
    pub(crate) fn expire_prepared_joins(
        &mut self,
        held: &mut std::collections::VecDeque<Job>,
        step: u64,
    ) {
        if self.prepared_joins.is_empty() {
            return;
        }
        let mut keep = Vec::with_capacity(self.prepared_joins.len());
        for prepared in std::mem::take(&mut self.prepared_joins) {
            // The proposal is created after the boundary that did not admit
            // it; eight boundaries is four times the two-boundary join
            // handshake and bounds a snapshot row/page lease held for a lane
            // the world keeps refusing.
            let aged = step.saturating_sub(prepared.prepared_at) >= 8;
            if aged {
                let job = self.prepared_join_into_job(prepared);
                held.push_front(job);
            } else {
                keep.push(prepared);
            }
        }
        self.prepared_joins = keep;
    }

    /// Answer a prepared proposal the world has already refused.
    ///
    /// Every arm must leave the client with an answer on the wire, not a
    /// closed socket: a prepared lane's connection is deferred
    /// (`RefusalReply::Deferred`), so a typed body written here is buffered
    /// until the buffer is released, and a refusal that is only buffered is a
    /// silent close. On a buffered (non-streaming) cohort that is a per-lane
    /// refusal the front cannot pair with any answer, so one refused prepared
    /// lane fails the whole cohort instead of that lane.
    pub(crate) fn retire_prepared_join(&mut self, prepared: PreparedJoin, reason: &str) {
        let PreparedJoin {
            request, outcome, ..
        } = prepared;
        let error = anyhow::anyhow!("{reason}");
        // The proposal kept the request, so its headers still name the browser
        // grant the refusal must carry.
        let headers = request.3;
        match outcome {
            PreparedOutcome::Lane(mut lane) => {
                self.prefix_abandon_lane(
                    lane.slot,
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                self.release_lane_pages(&mut lane);
                // The proposal is being given up, so no plan will release its
                // facts; the terminal answer is this rank's to write.
                lane.sink.release_all();
                note_streaming_lane_failure_to(
                    &mut lane,
                    &mut self.metrics,
                    &error,
                    &mut self.context_dead,
                );
                lane.sink.release_deferred();
            }
            PreparedOutcome::Refused { mut conn } => {
                // The typed refusal was buffered when the addition was
                // attempted, and the connection already started: releasing the
                // buffer is the answer. `note_failure` would add nothing (a
                // started response is never replaced) and discarding first
                // would drop the only typed body this client will get.
                conn.release_deferred();
            }
            PreparedOutcome::Wait(stream) => {
                // No byte was ever written on this stream, so the typed
                // failure can go straight to the socket.
                let mut conn = NetConn::new(stream);
                grant_origin(&mut conn, &self.cors_origins, &headers);
                note_failure(&mut conn, &mut self.metrics, &error, self.context_dead);
            }
            PreparedOutcome::Deferred(row) => {
                let mut conn = NetConn::new(row.0);
                grant_origin(&mut conn, &self.cors_origins, &headers);
                note_failure(&mut conn, &mut self.metrics, &error, self.context_dead);
            }
        }
    }

    /// Apply one coordinated membership delta at one decode boundary.
    ///
    /// The coordinator hands every rank the same lane keys (the oldest
    /// announced cohort that every rank holds) and the same free-slot bound.
    /// This rank admits exactly that delta and reports the outcome through the
    /// confirmation barrier. No other source can add a lane to a running
    /// continuous wave: an unannounced tagged job stays queued.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn continuous_boundary(
        &mut self,
        held: &mut std::collections::VecDeque<Job>,
        lives: &mut Vec<Live>,
        joining: &mut Vec<Live>,
        deferred: &mut DeferredWave,
        ctx: &WaveAdmissionContext<'_>,
        step: &mut u64,
        admitted_here: &mut usize,
        oldest_admitted: &mut Option<std::time::Instant>,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<bool> {
        use crate::continuous::{LaneKey, Outcome};
        // The boundary itself is a world rendezvous, but the admission work
        // for each joining lane (tokenizer, page lease, state row) happens
        // here before the step plan. Count it: a peer waiting at the plan
        // board after this boundary must see progress, not a clock.
        self.note_plan_progress();
        // The membership's decoding fact must describe the set that was
        // actually decoding before this boundary: take it before pending
        // prefills are folded back into `lives`. A joiner still prefilling is
        // not a peer whose round a new pause delays.
        let local_decoding = !lives.is_empty();
        // Pending lanes already own a slot, pages, a snapshot row and a state
        // row. Put them back into the live vector for this boundary's
        // placement/occupancy checks; they are partitioned out again before
        // the decode step (their prefill ladder is not finished yet).
        lives.append(joining);
        // A job whose reader already answered it (a malformed row) never
        // reaches admission: cancel its lane so the cohort drops it without a
        // confirmation. Every rank's reader sees the same bytes, so the mask
        // agrees.
        let mut answered = 0u64;
        held.retain(|job| {
            if job.request.is_some() {
                return true;
            }
            if let Some(tag) = job.wave {
                ctx.admission.cancel(LaneKey::new(tag.id, tag.lane));
            }
            answered += 1;
            false
        });
        self.metrics.errors += answered;
        // A prepared join's slot is part of this rank's free capacity: the
        // board may admit that lane. The proposal does not reserve the slot —
        // a synchronous admission in the same decision can take it, and the
        // commit's `slot_is_next` check then discards the proposal and admits
        // the request through the ordinary path. Subtracting it here would
        // make one prepared lane deadlock the very decision that can adopt it.
        let free = count_free_slots(self.max_batch, lives);
        // A parked media/non-chat row needs the state row and page window a
        // live lane holds. While every rank reports one, offer no free lanes
        // to the boundary decision: the world adopts no further joins, so the
        // running cohort is finite and drains. The step plan then reports the
        // world idle and the parked row runs (docs/481 §3). The decision is
        // world-agreed because the round takes the minimum of every rank's
        // free count, and every rank derives this flag from the same park.
        //
        // A round queued behind the running one takes the same zero: it was
        // priced for the lane it follows and cannot be withdrawn, so a join
        // adopted here would ask for a fallback board that round overrides.
        // The join waits one boundary. The waiting join also closes the queue
        // for this step, so the next boundary finds no round and adopts it.
        let behind_queue = free > 0 && self.queued_round_holds_joins(lives.len());
        let free = if behind_queue || ctx.admission.drain_waiting() {
            0
        } else {
            free
        };
        if behind_queue
            && (!self.prepared_joins.is_empty() || held.iter().any(|job| job.wave.is_some()))
        {
            self.admission_join_active = true;
        }
        if self.is_leader() && !self.deterministic {
            if let Some(cost_us) = self.prefill_rung_costs.join_turn_cost_us() {
                ctx.admission.observe_join_turn_cost_us(cost_us);
            }
        }
        let peers = crate::continuous::JoinPeers {
            decoding: local_decoding,
        };
        let decision = ctx
            .admission
            .boundary_with_local(
                ctx.rank,
                *step,
                free,
                || {
                    held.iter()
                        .filter_map(|job| job.wave.map(|tag| LaneKey::new(tag.id, tag.lane)))
                        .chain(self.prepared_joins.iter().map(|prepared| prepared.key))
                },
                peers,
            )
            .map_err(anyhow::Error::new)?;
        let split = ctx.admission.last_wait_ns(ctx.rank)[0];
        self.acct_split(RoundSpan::AdmitWait, RoundSpan::AdmitWake, split);
        if self.trace_batch && decision.width_deferred != 0 {
            serve_out!(
                "[ batch ] busy join cap rank={} wave={} step={} resident_local={} \
                 eligible={} reserved={} width_deferred={}",
                ctx.rank,
                ctx.wave,
                *step,
                lives.len(),
                decision.admit.len() + decision.width_deferred,
                decision.admit.len(),
                decision.width_deferred
            );
        }
        // The world-wide decoding fact for this decision. A deferred host
        // return is only worth its pacing when a peer really decodes; with no
        // decode round to hide the slices behind, the admission keeps the
        // synchronous restore (C1 and a drained world stay unchanged). Every
        // rank reads the same OR, so the arm is world-identical.
        self.host_pacing_armed = decision.peers.decoding;
        // The world's join fact for the decisions the decode-stage vote
        // compares; the caller folds in the adopted joiners still prefilling.
        self.world_join_pending = decision.joins_pending;
        if let Some(stale) = decision.stale {
            // The world has already consumed this generation. Refuse only the
            // join lanes the coordinator settled, answer each on its own
            // socket with the same typed reason, and resume the running cohort
            // at the step the world can still accept. Never abort the world:
            // one stale delivery must not end the swarm.
            let mut kept = std::collections::VecDeque::with_capacity(held.len());
            while let Some(job) = held.pop_front() {
                let Some(tag) = job.wave else {
                    kept.push_back(job);
                    continue;
                };
                let key = LaneKey::new(tag.id, tag.lane);
                let Some(reason) = ctx.admission.refusal(key) else {
                    if ctx.admission.is_canceled(key) {
                        drop(job.stream);
                    } else {
                        kept.push_back(job);
                    }
                    continue;
                };
                let Job {
                    stream,
                    request,
                    enqueued_at: _,
                    wave: _,
                    wave_checked: _,
                    permit: _,
                } = job;
                let mut conn = NetConn::new(stream);
                if let Some((_, _, _, headers)) = request.as_ref() {
                    grant_origin(&mut conn, &self.cors_origins, headers);
                }
                let error = anyhow::anyhow!("{reason}");
                note_failure(&mut conn, &mut self.metrics, &error, self.context_dead);
            }
            *held = kept;
            // The same refusal scopes a prepared proposal: the world has
            // consumed its generation, so answering it from the proposal is
            // correct even though it is not in the held queue.
            let mut keep_prepared = Vec::with_capacity(self.prepared_joins.len());
            for prepared in std::mem::take(&mut self.prepared_joins) {
                if let Some(reason) = ctx.admission.refusal(prepared.key) {
                    self.retire_prepared_join(prepared, &reason);
                } else if ctx.admission.is_canceled(prepared.key) {
                    // The client is gone, so answer nothing; the proposal still
                    // owns a prefix ticket, a cache pin and a snapshot row.
                    // Route it through the same release the held queue uses.
                    let job = self.prepared_join_into_job(prepared);
                    drop(job.stream);
                } else {
                    keep_prepared.push(prepared);
                }
            }
            self.prepared_joins = keep_prepared;
            *step = stale.resume;
            Self::split_joining(lives, joining);
            self.world_join_pending |= !joining.is_empty();
            return Ok(true);
        }
        // The delta is taken by value below; remember whether the world named
        // any lane before that move.
        let has_delta = !decision.admit.is_empty();
        let mut admitted_prepared = if has_delta {
            extract_admitted_from_vec(&mut self.prepared_joins, &decision.admit, |prepared| {
                Some(prepared.key)
            })
        } else {
            Vec::new()
        };
        let mut admitted_jobs = if has_delta {
            let skip_from_prepared: Vec<bool> =
                admitted_prepared.iter().map(Option::is_some).collect();
            extract_admitted_from_deque(held, &decision.admit, &skip_from_prepared, |job| {
                job.wave.map(|tag| LaneKey::new(tag.id, tag.lane))
            })
        } else {
            Vec::new()
        };
        if decision.admit.len() > 1 {
            if let Some(degree) = self
                .rank_world()
                .filter(|w| !w.parallelism().is_dp_ep())
                .map(|w| w.degree())
                .filter(|&d| d > 1)
            {
                let mut prep_targets: Vec<(&str, &str, &[u8], &str)> =
                    Vec::with_capacity(decision.admit.len());
                for job in admitted_jobs.iter().flatten() {
                    if let Some((method, path, body, headers)) = job.request.as_ref() {
                        prep_targets.push((
                            method.as_str(),
                            path.as_str(),
                            body.as_slice(),
                            headers.as_str(),
                        ));
                    }
                }
                if prep_targets.len() > 1 {
                    for idx in lpt_worksteal_order(prep_targets.len(), self.rank, degree, |i| {
                        prep_targets[i].2.len()
                    }) {
                        let (method, path, body, headers) = prep_targets[idx];
                        self.note_plan_progress();
                        pre_prepare_batch_lane_for_cache(self, method, path, body, headers);
                    }
                }
            }
        }
        let lives_before = lives.len();
        let mut slot_tracker =
            has_delta.then(|| OccupiedSlotTracker::from_lives(lives, self.max_batch));
        let mut pending: Vec<PendingAdmission> = Vec::with_capacity(decision.admit.len());
        let mut results: Vec<(LaneKey, Outcome)> = Vec::with_capacity(decision.admit.len());
        for (admit_idx, key) in decision.admit.into_iter().enumerate() {
            // One joining lane's tokenizer, page lease and state row is the
            // work the step plan waits behind; publish it per lane.
            self.note_plan_progress();
            let mut prepared_fallback: Option<(
                std::net::TcpStream,
                (String, String, Vec<u8>, String),
                std::time::Instant,
                Option<WaveTag>,
            )> = None;
            let continuation = match admitted_prepared[admit_idx].as_mut() {
                Some(prepared) => prepared.continuation.take(),
                None => admitted_jobs[admit_idx]
                    .as_mut()
                    .and_then(|job| job.permit.take())
                    .and_then(PendingPermit::into_read),
            };
            if let Some(PreparedJoin {
                enqueued_at,
                wave,
                request,
                outcome,
                ..
            }) = admitted_prepared[admit_idx].take()
            {
                match outcome {
                    PreparedOutcome::Lane(mut lane) => {
                        let slot = lane.slot;
                        if lane.done {
                            // The board named this proposal, so the request is
                            // served; a proposal the board never names is not
                            // captured here (it may be re-admitted later, and
                            // that admission captures it).
                            self.capture_request(&request.0, &request.1, &request.2, &request.3);
                            if lane.streaming {
                                lane.stream_keepalive = self.sse_keepalive;
                                let _ = begin_lane_stream(&mut lane);
                            }
                            pending.push(PendingAdmission {
                                continuation,
                                key,
                                enqueued_at,
                                wave,
                                request,
                                outcome: PendingOutcome::Lane(lane),
                            });
                            results.push((key, Outcome::Admitted));
                            continue;
                        }
                        let next_free = slot_tracker
                            .as_mut()
                            .expect("slot_tracker built when has_delta")
                            .next_free_slot();
                        let slot_is_next = usize::try_from(slot)
                            .ok()
                            .is_some_and(|slot| next_free == Some(slot));
                        // The proposal's prebuilt first rung is keyed by its
                        // physical slot: `page_tables`, `request_state_rows`
                        // and the row-slot rows were copied at `slot * row`
                        // while the lane was a proposal, and the slot is
                        // deliberately not reserved. Another lane admitted into
                        // it between the proposal and this decision staged its
                        // own rows there; if it has left again, the slot is
                        // free and next again, so the two checks below cannot
                        // see the reuse and the rung would launch against that
                        // lane's rows.
                        //
                        // The slot's admission epoch is the witness. Every
                        // admission path issues one for the slot it stages
                        // (`prefix_admit_inner` -> `admission_epoch`), and this
                        // lane carries the one its own admission was issued;
                        // a later admission in the same slot advances it. A
                        // miss means the slot changed hands, so the proposal is
                        // discarded and the request is admitted through the same
                        // synchronous path the taken-slot case uses: every rank
                        // still admits exactly the lane the board named, at the
                        // slot the shared `lives` set picks.
                        let slot_epoch_unchanged = self
                            .last_admitted_epoch
                            .get(&slot)
                            .is_some_and(|issued| *issued == lane.resume.generation);
                        // A deferred return whose ticket disappeared (a DMA
                        // failure) is no longer a hit this or any rank can
                        // promote. Discard the proposal and re-admit through
                        // the ordinary (miss) path instead of holding a slot
                        // for a ticket that will never reach Ready.
                        let host_ticket_live = !lane.host_return_pending()
                            || self.host_restore_pending_for(lane.slot).is_some();
                        let slot_occupied = slot_tracker
                            .as_ref()
                            .expect("slot_tracker built when has_delta")
                            .is_occupied(slot, lives);
                        if slot_occupied
                            || !slot_is_next
                            || !slot_epoch_unchanged
                            || !host_ticket_live
                        {
                            // A synchronous admission in this same decision, or
                            // a lane retired/finished since the proposal, moved
                            // the next free slot; or the slot was handed to
                            // another lane and freed again, so the prebuilt
                            // rung is stale. The plan keys lanes by slot, so the
                            // prepared rank must not keep a slot the synchronous
                            // path would not pick; discard the proposal and
                            // admit through the ordinary path.
                            self.prefix_abandon_lane(
                                lane.slot,
                                lane.prefix_ticket.take(),
                                lane.resume.prefix_slot,
                                lane.resume.snapshot_slot,
                            );
                            self.release_lane_pages(&mut lane);
                            prepared_fallback =
                                Some((lane.sink.into_stream(), request, enqueued_at, wave));
                        } else {
                            // The board named this proposal and its slot is
                            // still the next free one, so the request is
                            // served. Capture once here; a discarded proposal
                            // is admitted (and captured) by the synchronous
                            // path below instead.
                            self.capture_request(&request.0, &request.1, &request.2, &request.3);
                            // The lane was staged off the boundary, so it is
                            // resident before any later admission in this
                            // decision picks its slot or page window.
                            if lane.streaming {
                                lane.stream_keepalive = self.sse_keepalive;
                                let _ = begin_lane_stream(&mut lane);
                            }
                            lives.push(lane);
                            slot_tracker
                                .as_mut()
                                .expect("slot_tracker built when has_delta")
                                .mark_occupied(slot);
                            pending.push(PendingAdmission {
                                continuation,
                                key,
                                enqueued_at,
                                wave,
                                request,
                                outcome: PendingOutcome::Resident { slot },
                            });
                            results.push((key, Outcome::Admitted));
                            continue;
                        }
                    }
                    PreparedOutcome::Refused { conn } => {
                        pending.push(PendingAdmission {
                            continuation,
                            key,
                            enqueued_at,
                            wave,
                            request,
                            outcome: PendingOutcome::Refused { conn },
                        });
                        results.push((key, Outcome::Refused));
                        continue;
                    }
                    PreparedOutcome::Wait(stream) => {
                        pending.push(PendingAdmission {
                            continuation,
                            key,
                            enqueued_at,
                            wave,
                            request,
                            outcome: PendingOutcome::Wait(stream),
                        });
                        results.push((key, Outcome::Retry));
                        continue;
                    }
                    PreparedOutcome::Deferred(row) => {
                        pending.push(PendingAdmission {
                            continuation,
                            key,
                            enqueued_at,
                            wave,
                            request,
                            outcome: PendingOutcome::Deferred(row),
                        });
                        results.push((key, Outcome::Refused));
                        continue;
                    }
                }
            }
            let (stream, request, enqueued_at, wave) = match prepared_fallback {
                Some(fallback) => fallback,
                None => {
                    let Some(Job {
                        stream,
                        request,
                        enqueued_at,
                        wave,
                        wave_checked: _,
                        permit: _,
                    }) = admitted_jobs[admit_idx].take()
                    else {
                        anyhow::bail!(
                            "the boundary handed out lane {}:{} that this rank does not hold",
                            key.wave,
                            key.lane
                        );
                    };
                    (
                        stream,
                        request.expect("a requestless job is canceled before the boundary"),
                        enqueued_at,
                        wave,
                    )
                }
            };
            let (method, path, body, headers) = request;
            let Some(slot) = slot_tracker
                .as_mut()
                .expect("slot_tracker built when has_delta")
                .next_free_slot()
            else {
                pending.push(PendingAdmission {
                    continuation,
                    key,
                    enqueued_at,
                    wave,
                    request: (method, path, body, headers),
                    outcome: PendingOutcome::Wait(stream),
                });
                results.push((key, Outcome::Retry));
                continue;
            };
            // The admission (slot, pages, state row and the staged ladder) is
            // host work between two world rounds.
            let admit_began = std::time::Instant::now();
            let attempt = self.admit_one_attempt(
                stream,
                &method,
                &path,
                &body,
                &headers,
                slot,
                lives,
                RefusalReply::Deferred,
                // A join takes its rank-local reservation here: the boundary
                // admits it from whatever this rank's cache holds and stages
                // its ladder from that span. The next plan requires all four
                // ranks' restored prefixes to agree; a disagreement demotes the
                // lane to token zero and re-stages it at the following
                // boundary, because the ladder is staged before the plan. The
                // hit fast lane is reachable only through this path (slice 2
                // of `docs/458-plan-work-and-hit-lane.md`).
                true,
                self.host_pacing_armed,
                Some(enqueued_at),
            )?;
            match attempt {
                AdmissionAttempt::Lane(mut lane) => {
                    // The synchronous join seam: a request the world board
                    // named at this boundary and this rank admitted here. The
                    // prepared-proposal seams above capture their own lanes;
                    // `Wait`/`Deferred`/`Refused` are not served from this
                    // call.
                    self.capture_request(&method, &path, &body, &headers);
                    if lane.host_return_pending() {
                        // No resident source entry exists yet, so there is no
                        // ladder to stage. Keep the lane in `lives` for the
                        // rest of this decision so later admissions see its
                        // slot and reserved snapshot row as occupied; the
                        // post-confirmation Resident arm then moves it to
                        // `joining` before this boundary's plan report. The
                        // all-ready plan authorises promotion, and only the
                        // following plan prices its first rung.
                        let slot = lane.slot;
                        if lane.streaming {
                            lane.stream_keepalive = self.sse_keepalive;
                            let _ = begin_lane_stream(&mut lane);
                        }
                        lives.push(lane);
                        slot_tracker
                            .as_mut()
                            .expect("slot_tracker built when has_delta")
                            .mark_occupied(slot);
                        pending.push(PendingAdmission {
                            continuation,
                            key,
                            enqueued_at,
                            wave,
                            request: (method, path, body, headers),
                            outcome: PendingOutcome::Resident { slot },
                        });
                        results.push((key, Outcome::Admitted));
                        continue;
                    }
                    if let Err(e) = self.stage_batch(std::slice::from_mut(&mut lane)) {
                        note_streaming_lane_failure_to(
                            &mut lane,
                            &mut self.metrics,
                            &e,
                            &mut self.context_dead,
                        );
                        if first_error.is_none() {
                            *first_error = Some(e);
                        }
                        pending.push(PendingAdmission {
                            continuation,
                            key,
                            enqueued_at,
                            wave,
                            request: (method, path, body, headers),
                            outcome: PendingOutcome::Lane(lane),
                        });
                        results.push((key, Outcome::Refused));
                        continue;
                    }
                    // Stage the lane's prefill ladder before the response
                    // header is buffered. Staging is host work (no launch), so
                    // a ladder this lane cannot run - no sampling launch, or a
                    // graph capacity refusal - is a typed status the world can
                    // still refuse before any byte reaches the client, instead
                    // of an empty `200` stream with an error frame behind it.
                    //
                    // A CPU replay has no package or device to prefill. The
                    // admission and stage above are the real ones; the lane is
                    // ready so a test can drive this boundary's slot, page and
                    // state-row reservations without a GPU.
                    // A joiner is priced against the lane already live plus
                    // itself. `.max(1)` counted an empty world as two lanes,
                    // so the lone joiner took `MultiLane`/dense before any
                    // table was read -- the same defect the mid-wave site
                    // fixed, on the path the GPU receipt names (`docs/440`).
                    let cohort = lives.len() + 1;
                    #[cfg(test)]
                    self.join_cohorts.push(cohort);
                    let join_cap = self.admission_prefill_chunk;
                    #[cfg(test)]
                    let prefill = if self.scripted.is_some() {
                        // A CPU replay has no package or device to prefill, so
                        // the lane is admitted decode-ready. Production's
                        // ladder publish is what gives it the next input; the
                        // replay must carry the same fact. A decode-ready lane
                        // with the fail-closed `-1` sentinel would be settled
                        // by the `request_pending_token` read on the rank that
                        // carries it and not on its peers, which is a
                        // rank-vs-rank lane-set disagreement at the launch
                        // gate. The front's live-lane handoff now joins such a
                        // lane mid-wave instead of making it an initial wave,
                        // so the publication has to be simulated here rather
                        // than inherited from the wave's admission.
                        if lane.pending < 0 {
                            lane.pending =
                                crate::serve::sim4::prefill_token(lane.slot).map_or(-1, i64::from);
                        }
                        Ok(true)
                    } else {
                        self.prefill_begin_with_cap(&mut lane, Some(join_cap), cohort)
                    };
                    #[cfg(not(test))]
                    let prefill = self.prefill_begin_with_cap(&mut lane, Some(join_cap), cohort);
                    match prefill {
                        Ok(_) => {
                            self.note_gap_admit(
                                lane.slot,
                                crate::serve::round_trace::micros(
                                    admit_began,
                                    std::time::Instant::now(),
                                ),
                            );
                            #[cfg(test)]
                            if self.scripted.is_some()
                                && self.join_preadmit
                                && lane.prefill.is_none()
                                && !lane.done
                            {
                                lane.prefill = Some(Box::new(Self::scripted_prefill_ladder(&lane)));
                            }
                            // The request is admitted and its prefill starts
                            // now, so commit the 200 header here. The connection
                            // is deferred: the header is buffered until the
                            // world confirms the lane, and the writer is
                            // attached at release (see `release_lane_deferred`).
                            if lane.streaming {
                                lane.stream_keepalive = self.sse_keepalive;
                                let _ = begin_lane_stream(&mut lane);
                            }
                            if self.trace_batch {
                                serve_out!(
                                    "[ batch ] continuous admit slot {slot} prompt {} budget \
                                     {} cap {join_cap} state={} snapshot={}",
                                    lane.ids.len(),
                                    lane.budget,
                                    lane.state_slot,
                                    lane.resume.snapshot_slot
                                );
                            }
                            // The successfully admitted lane keeps its lease in
                            // `lives` for the rest of this boundary, so the next
                            // lane in the same decision sees that slot, page
                            // window and snapshot row as occupied. A done lane is
                            // still handed to the post-confirmation path that
                            // finishes it.
                            let outcome = if lane.done {
                                PendingOutcome::Lane(lane)
                            } else {
                                let slot = lane.slot;
                                lives.push(lane);
                                slot_tracker
                                    .as_mut()
                                    .expect("slot_tracker built when has_delta")
                                    .mark_occupied(slot);
                                PendingOutcome::Resident { slot }
                            };
                            pending.push(PendingAdmission {
                                continuation,
                                key,
                                enqueued_at,
                                wave,
                                request: (method, path, body, headers),
                                outcome,
                            });
                            results.push((key, Outcome::Admitted));
                        }
                        Err(e) => {
                            note_streaming_lane_failure_to(
                                &mut lane,
                                &mut self.metrics,
                                &e,
                                &mut self.context_dead,
                            );
                            if first_error.is_none() {
                                *first_error = Some(e);
                            }
                            pending.push(PendingAdmission {
                                continuation,
                                key,
                                enqueued_at,
                                wave,
                                request: (method, path, body, headers),
                                outcome: PendingOutcome::Lane(lane),
                            });
                            results.push((key, Outcome::Refused));
                        }
                    }
                }
                AdmissionAttempt::Refused { conn } => {
                    pending.push(PendingAdmission {
                        continuation,
                        key,
                        enqueued_at,
                        wave,
                        request: (method, path, body, headers),
                        outcome: PendingOutcome::Refused { conn },
                    });
                    results.push((key, Outcome::Refused));
                }
                AdmissionAttempt::Deferred(row) => {
                    // A media/non-batchable row cannot join a decode step. It is
                    // answered at the wave's deferred seam; the coordinator
                    // drops it from the membership delta.
                    pending.push(PendingAdmission {
                        continuation,
                        key,
                        enqueued_at,
                        wave,
                        request: (method, path, body, headers),
                        outcome: PendingOutcome::Deferred(row),
                    });
                    results.push((key, Outcome::Refused));
                }
                AdmissionAttempt::Wait(row) => {
                    pending.push(PendingAdmission {
                        continuation,
                        key,
                        enqueued_at,
                        wave,
                        request: (method, path, body, headers),
                        outcome: PendingOutcome::Wait(row.0),
                    });
                    results.push((key, Outcome::Retry));
                }
            }
        }
        // A delta the world did not name has nothing to confirm: every rank
        // reports an empty list, the lane set is empty on every rank and the
        // membership does not move. The boundary already advanced the
        // confirmation generation under the lock (`WorldAdmission::boundary`),
        // so taking the barrier here would only park every rank for a value
        // none of them sends. The no-join word returns this same empty delta
        // on a step that takes no boundary at all.
        let confirmation = if has_delta {
            let confirmation = ctx
                .admission
                .confirm(ctx.rank, *step, &results)
                .map_err(anyhow::Error::new)?;
            let split = ctx.admission.last_wait_ns(ctx.rank)[1];
            self.acct_split(RoundSpan::AdmitWait, RoundSpan::AdmitWake, split);
            confirmation
        } else {
            crate::continuous::Confirmation {
                epoch: decision.epoch,
                ..crate::continuous::Confirmation::default()
            }
        };
        self.note_admission_class("join", confirmation.admitted.len());
        let mut admit_pos = 0usize;
        let mut retry_pos = 0usize;
        let mut resident_cursor = lives_before;
        let mut retries: Vec<Job> = Vec::new();
        for entry in pending {
            let key = entry.key;
            let is_admitted = if confirmation.admitted.get(admit_pos) == Some(&key) {
                admit_pos += 1;
                true
            } else {
                confirmation.admitted[admit_pos..].contains(&key)
            };
            let is_retried = if !is_admitted {
                if confirmation.retry.get(retry_pos) == Some(&key) {
                    retry_pos += 1;
                    true
                } else {
                    confirmation.retry[retry_pos..].contains(&key)
                }
            } else {
                false
            };
            if is_admitted {
                *admitted_here += 1;
                let at = entry.enqueued_at;
                *oldest_admitted = Some(oldest_admitted.map_or(at, |old| old.min(at)));
                match entry.outcome {
                    PendingOutcome::Resident { slot } => {
                        // The lane has been in `lives` since its prefill
                        // succeeded, so every later admission in this decision
                        // already saw its slot/page/row. Only the buffered SSE
                        // header still waits for the world's confirmation.
                        let index = if lives
                            .get(resident_cursor)
                            .is_some_and(|lane| lane.slot == slot)
                        {
                            resident_cursor
                        } else {
                            let Some(index) = lives.iter().position(|lane| lane.slot == slot)
                            else {
                                anyhow::bail!(
                                    "admitted lane at slot {slot} is missing from the live set"
                                );
                            };
                            index
                        };
                        if lives[index].host_return_pending() {
                            // A prepared deferred return kept its slot visible
                            // to the decision's later admissions. It has no
                            // staged ladder, so it leaves the decode set for
                            // `joining` before this boundary's plan report.
                            let mut lane = lives.remove(index);
                            if index < resident_cursor {
                                resident_cursor -= 1;
                            }
                            release_lane_deferred(&mut lane);
                            joining.push(lane);
                        } else {
                            release_lane_deferred(&mut lives[index]);
                            if index == resident_cursor {
                                resident_cursor += 1;
                            }
                        }
                    }
                    PendingOutcome::Lane(mut lane) => {
                        // The SSE header (if any) was buffered until the world's
                        // confirmation; it is committed now, before the decode step.
                        // A deferred return skipped the admission-time prefill
                        // header, so start it here exactly as a staged joiner does.
                        if lane.host_return_pending() && lane.streaming {
                            lane.stream_keepalive = self.sse_keepalive;
                            let _ = begin_lane_stream(&mut lane);
                        }
                        release_lane_deferred(&mut lane);
                        if lane.host_return_pending() {
                            // The ticket is still uploading (or ready but not
                            // promoted). Nothing is staged; the plan report
                            // carries the pending/ready phase and keeps the
                            // lane out of the decode set until a later plan
                            // authorises promotion.
                            joining.push(lane);
                        } else if lane.done {
                            // The boundary plan is this lane's first world
                            // agreement. Answering it before the plan could
                            // publish a success on this rank while a peer's
                            // report retires the same lane; the post-plan block
                            // finishes it.
                            lives.push(lane);
                        } else if lane.prefill.is_some() || lane.mtp_prefill.is_some() {
                            joining.push(lane);
                        } else {
                            // An MTP lane whose staged ladder already completed
                            // (or a lane that needs no prefill) is ready to
                            // decode now.
                            lives.push(lane);
                        }
                    }
                    _ => {
                        let reason = format!(
                            "rank {} was told lane {}:{} is admitted but did not admit it",
                            ctx.rank, key.wave, key.lane
                        );
                        ctx.admission.abort(reason.clone());
                        anyhow::bail!(reason);
                    }
                }
            } else if is_retried {
                match entry.outcome {
                    PendingOutcome::Lane(mut lane) => {
                        // A rank-local capacity difference: withdraw the
                        // reservation and requeue the original request. The
                        // lane never launched, so this is a pure resource
                        // release.
                        let ticket = lane.prefix_ticket.take();
                        self.prefix_abandon_lane(
                            lane.slot,
                            ticket,
                            lane.resume.prefix_slot,
                            lane.resume.snapshot_slot,
                        );
                        self.release_lane_pages(&mut lane);
                        let stream = lane.sink.into_stream();
                        retries.push(Job {
                            stream,
                            request: Some(entry.request),
                            enqueued_at: entry.enqueued_at,
                            wave: entry.wave,
                            wave_checked: true,
                            permit: entry.continuation.map(PendingPermit::retry),
                        });
                    }
                    PendingOutcome::Resident { slot } => {
                        // The lane was already staged into `lives`; withdraw
                        // its slot, page window and snapshot row before the
                        // request is re-queued for a later boundary.
                        let mut lane = take_resident_at_cursor(lives, slot, &mut resident_cursor)?;
                        let ticket = lane.prefix_ticket.take();
                        self.prefix_abandon_lane(
                            lane.slot,
                            ticket,
                            lane.resume.prefix_slot,
                            lane.resume.snapshot_slot,
                        );
                        self.release_lane_pages(&mut lane);
                        let stream = lane.sink.into_stream();
                        retries.push(Job {
                            stream,
                            request: Some(entry.request),
                            enqueued_at: entry.enqueued_at,
                            wave: entry.wave,
                            wave_checked: true,
                            permit: entry.continuation.map(PendingPermit::retry),
                        });
                    }
                    PendingOutcome::Refused { mut conn } => {
                        // The refusal was buffered, so the lane can be retried
                        // with its original connection and request bytes.
                        conn.discard_deferred();
                        let stream = conn.into_stream();
                        retries.push(Job {
                            stream,
                            request: Some(entry.request),
                            enqueued_at: entry.enqueued_at,
                            wave: entry.wave,
                            wave_checked: true,
                            permit: entry.continuation.map(PendingPermit::retry),
                        });
                    }
                    PendingOutcome::Wait(stream) => retries.push(Job {
                        stream,
                        request: Some(entry.request),
                        enqueued_at: entry.enqueued_at,
                        wave: entry.wave,
                        wave_checked: true,
                        permit: entry.continuation.map(PendingPermit::retry),
                    }),
                    PendingOutcome::Deferred(row) => {
                        deferred.reads.extend(entry.continuation);
                        deferred.push(row);
                    }
                }
            } else {
                // Every rank refused this lane; each rank sends what it
                // buffered. A lane that never started flushes a typed refusal
                // status; a streaming lane whose prefill failed after
                // `begin_sse` flushes the 200 header plus its typed terminal
                // error frame, never an empty successful stream.
                match entry.outcome {
                    PendingOutcome::Refused { mut conn } => conn.release_deferred(),
                    PendingOutcome::Deferred(row) => {
                        deferred.reads.extend(entry.continuation);
                        deferred.push(row);
                    }
                    PendingOutcome::Lane(mut lane) => {
                        // The lane failed locally after admission (stage or
                        // prefill), so its typed failure is the refusal.
                        let ticket = lane.prefix_ticket.take();
                        self.prefix_abandon_lane(
                            lane.slot,
                            ticket,
                            lane.resume.prefix_slot,
                            lane.resume.snapshot_slot,
                        );
                        self.release_lane_pages(&mut lane);
                        lane.sink.release_deferred();
                        drop(lane);
                    }
                    PendingOutcome::Resident { slot } => {
                        // Defensive: a lane reported admitted locally should
                        // not be refused by the world, but if it is, its lease
                        // returns exactly as a failed lane's does.
                        let mut lane = take_resident_at_cursor(lives, slot, &mut resident_cursor)?;
                        let ticket = lane.prefix_ticket.take();
                        self.prefix_abandon_lane(
                            lane.slot,
                            ticket,
                            lane.resume.prefix_slot,
                            lane.resume.snapshot_slot,
                        );
                        self.release_lane_pages(&mut lane);
                        lane.sink.release_deferred();
                        drop(lane);
                    }
                    PendingOutcome::Wait(_) => {
                        let reason = format!(
                            "rank {} retried lane {}:{} but the world refused it",
                            ctx.rank, key.wave, key.lane
                        );
                        ctx.admission.abort(reason.clone());
                        anyhow::bail!(reason);
                    }
                }
            }
        }
        // Retry lanes keep their original arrival stamp and stay at the front
        // of the queue, FIFO with the cohort they came from.
        for job in retries.into_iter().rev() {
            held.push_front(job);
        }
        // A lane canceled while it waited was never admitted by any rank;
        // dropping its stream closes the front's read without a response.
        if !held.is_empty() {
            held.retain(|job| {
                !job.wave
                    .is_some_and(|tag| ctx.admission.is_canceled(LaneKey::new(tag.id, tag.lane)))
            });
        }
        Self::split_joining(lives, joining);
        // An adopted joiner still prefilling is a world fact: the confirmation
        // admitted the same lanes everywhere and the plan names their turns.
        self.world_join_pending |= !joining.is_empty();
        let _ = confirmation;
        Ok(false)
    }

    /// Ready lanes decode now; pending lanes carry a stored prefill ladder and
    /// are stepped one launch at a time by the caller. `lives` arrives holding
    /// both sets because the boundary put pending lanes back for placement and
    /// occupancy checks.
    pub(crate) fn split_joining(lives: &mut Vec<Live>, joining: &mut Vec<Live>) {
        let is_joining = |lane: &Live| {
            // A deferred host return intentionally stages no ladder until the
            // all-Ready plan promotes it. It is still a joiner: routing it to
            // the decode set here would launch a row with no restored bytes.
            // Promotion and restage both leave a staged ladder, so this arm
            // only carries a ticket that is still Pending/Ready.
            lane.prefill.is_some() || lane.mtp_prefill.is_some() || lane.host_return_pending()
        };
        let Some(first) = lives.iter().position(is_joining) else {
            return;
        };
        if lives[first + 1..].iter().all(is_joining) {
            joining.extend(lives.drain(first..));
            return;
        }
        let mut tail_ready = Vec::with_capacity(lives.len() - first - 1);
        for lane in lives.drain(first..) {
            if is_joining(&lane) {
                joining.push(lane);
            } else {
                tail_ready.push(lane);
            }
        }
        lives.append(&mut tail_ready);
    }

    /// Feed at most one bounded host-return slice for one real local decode
    /// round.
    ///
    /// `round` is the rank's monotonic decode-round token (`trace_step`), never
    /// repeated for a second slice. The tier fences the slice before returning,
    /// so no DMA outlives the round.
    pub(crate) fn advance_host_return(&mut self, round: u64, lives: &[Live]) {
        let shadow_remaining = self.host_restore_take_shadow_remaining(round);
        if !self.host_restore_has_pending() {
            return;
        }
        let budget = match shadow_remaining {
            Some(0) => return,
            Some(rem) => rem,
            None => self.host_restore_quantum().max(1),
        };
        let _ = self.host_restore_advance(budget, round, lives);
    }

    /// Feed one bounded slice on an iteration that ran no local decode launch
    /// (this rank holds no decoding lane, or the world is drained).
    ///
    /// The token is the tier's drain sentinel, so the bytes land in
    /// `drain_bytes`/`drain_us` and never in `slices`/`peer_rounds`: an empty
    /// local iteration must not pass the overlap profile as a decode round.
    /// The slice is still bounded — not a whole-image catch-up — so even a
    /// peer that reaches the next boundary is not held for the full image.
    pub(crate) fn advance_host_return_uncredited(&mut self, lives: &[Live]) {
        let shadow_remaining = self.host_restore_take_uncredited_shadow_remaining();
        if !self.host_restore_has_pending() {
            return;
        }
        let budget = match shadow_remaining {
            Some(0) => return,
            Some(rem) => rem,
            None => self.host_restore_quantum().max(1),
        };
        let _ = self.host_restore_advance(budget, u64::MAX, lives);
    }

    /// Apply the all-Ready vote: publish every deferred return the plan named,
    /// re-admit it through the normal resident hit path, and stage its ladder.
    ///
    /// The plan is the only authority. This runs after the plan and before any
    /// prefill launch; it names no turn, so nothing consumes the restored span
    /// in this boundary. A finish/re-admit failure on one rank leaves that
    /// rank on the miss ladder, and the next boundary's prefix vote demotes
    /// the promoted peers to the same miss — no rank consumes a restore the
    /// world did not agree to.
    pub(crate) fn apply_planned_stage_restore(
        &mut self,
        work: &crate::launch_plan::StepWork,
        lives: &mut Vec<Live>,
        joining: &mut Vec<Live>,
    ) -> Result<()> {
        if work.stage_restore.is_empty() {
            return Ok(());
        }
        let mut pool: Vec<Live> = std::mem::take(lives);
        pool.append(joining);
        let cohort = pool.len().max(1);
        let mut failed: Option<anyhow::Error> = None;
        let mut index = 0usize;
        while index < pool.len() {
            if !work.stage_restore.contains(&pool[index].slot) {
                index += 1;
                continue;
            }
            // Publishing and staging a returned image is admission work again.
            self.note_plan_progress();
            let lane = pool.remove(index);
            match self.promote_host_return(lane, &mut pool, cohort) {
                Ok(lane) => {
                    pool.insert(index, lane);
                    index += 1;
                }
                Err(failed_lane) => {
                    let (lane, error) = *failed_lane;
                    pool.insert(index, lane);
                    failed = Some(error);
                    break;
                }
            }
        }
        Self::split_joining(&mut pool, joining);
        *lives = pool;
        match failed {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Publish one deferred return and stage the ladder its promoted entry
    /// supports. Routine failures fall back to the miss path and stay in the
    /// joining set; only a staging fault that cannot produce any ladder is
    /// returned to fail the step.
    pub(crate) fn promote_host_return(
        &mut self,
        lane: Live,
        siblings: &mut [Live],
        cohort: usize,
    ) -> std::result::Result<Live, Box<(Live, anyhow::Error)>> {
        self.promote_host_return_with_defer(lane, siblings, cohort, false)
    }

    /// Publish one deferred return and stage the ladder its promoted entry
    /// supports, optionally deferring promotion on transient `PrefixNoRow`
    /// (`snapshot_capacity`) instead of demoting/failing an already-200-OK
    /// DP-EP stream while active non-pending siblings are still retiring.
    pub(crate) fn promote_host_return_with_defer(
        &mut self,
        mut lane: Live,
        siblings: &mut [Live],
        cohort: usize,
        defer_on_snapshot_capacity: bool,
    ) -> std::result::Result<Live, Box<(Live, anyhow::Error)>> {
        if !lane.host_return_pending() {
            return Ok(lane);
        }
        if !lane.host_return_published() && !self.host_restore_finish_for(lane.slot) {
            // The ticket rolled back (an incomplete/failed fence). This rank
            // can only run the miss ladder; the plan's next prefix vote makes
            // that the world's decision too.
            lane.host_origin = None;
            lane.resume.prefix_len = 0;
            lane.resume.prefix_slot = 0;
            lane.resume.snapshot_slot = 0;
            return self.demote_host_return_or_hold(lane, siblings, cohort);
        }
        // The entry is now resident. Pin it through the ordinary hit path,
        // but never scan the parked tier again: this is the voted publication.
        let slot = lane.slot;
        self.suppress_host_candidate = true;
        let admission = self.prefix_admit_with_cohort_arm_and_salt(
            lane.reply.prefix_route(),
            siblings,
            slot as usize,
            &lane.ids,
            lane.budget,
            lane.streaming,
            lane.reasoning_expected,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: slot as usize,
                max_batch: self.max_batch,
                page_rebinding_measured: true,
            },
            lane.resume.page_base,
            true,
            self.requires_spec_checkpoint(
                cohort,
                self.prefills_dense(lane.logprobs.is_some(), &lane.sampling),
                lane.needs_packed_mask(),
            ),
            lane.cache_salt,
        );
        self.suppress_host_candidate = false;
        let admission = match admission {
            Ok(admission) => admission,
            Err(PrefixNoRow) => {
                if defer_on_snapshot_capacity {
                    // Keep the freshly published entry resident in `self.cached`
                    // and retry promotion after an active sibling retires and
                    // frees a destination snapshot row.
                    lane.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
                    lane.resume.snapshot_slot = HOST_RETURN_PUBLISHED_SNAPSHOT_SLOT;
                    return Ok(lane);
                }
                // The published entry is not consumable here (no row for the
                // hit's destination). Run the miss; the peer plan demotes.
                return self.demote_host_return_or_hold(lane, siblings, cohort);
            }
        };
        if let Err(error) = self.attach_host_hit(&mut lane, admission, siblings) {
            serve_err!(
                "[  warn  ] Host tier. promoted return for slot {slot} could not take its \
                 destination ({error:#}); re-staging the miss"
            );
            return self.demote_host_return_or_hold(lane, siblings, cohort);
        }
        let cap = Some(self.admission_prefill_chunk);
        #[cfg(test)]
        let staged = if self.scripted.is_some() {
            Ok(())
        } else {
            self.stage_batch(std::slice::from_mut(&mut lane))
                .and_then(|()| {
                    self.pre_admitting = true;
                    let staged = self.prefill_begin_with_cap(&mut lane, cap, cohort);
                    self.pre_admitting = false;
                    staged.map(|_| ())
                })
        };
        #[cfg(not(test))]
        let staged = self
            .stage_batch(std::slice::from_mut(&mut lane))
            .and_then(|()| {
                self.pre_admitting = true;
                let staged = self.prefill_begin_with_cap(&mut lane, cap, cohort);
                self.pre_admitting = false;
                staged.map(|_| ())
            });
        match staged {
            Ok(()) => Ok(lane),
            Err(error) => {
                serve_err!(
                    "[  warn  ] Host tier. promoted return for slot {slot} could not stage \
                     ({error:#}); re-staging the miss"
                );
                // The promoted hit is pinned and ticketed; the fallback
                // returns that pin/ticket before taking the fresh miss window.
                self.demote_host_return_or_hold(lane, siblings, cohort)
            }
        }
    }

    /// Fall back from a promoted return to the miss ladder every rank can run.
    /// If even that admission cannot be staged, keep the lane with its typed
    /// failure: the next step plan retires it on every rank instead of
    /// aborting the world for one rank-local capacity refusal.
    pub(crate) fn demote_host_return_or_hold(
        &mut self,
        lane: Live,
        siblings: &mut [Live],
        cohort: usize,
    ) -> std::result::Result<Live, Box<(Live, anyhow::Error)>> {
        match self.restage_demoted_join(lane, siblings, cohort) {
            Ok(lane) => Ok(lane),
            Err(failed) => {
                let (mut lane, error) = *failed;
                lane.failure.get_or_insert(error);
                Ok(lane)
            }
        }
    }

    /// Take the destination row and suffix lease a promoted hit needs, exactly
    /// as the ordinary join admission does, then copy them onto the lane.
    fn attach_host_hit(
        &mut self,
        lane: &mut Live,
        admission: PrefixAdmission,
        siblings: &mut [Live],
    ) -> Result<()> {
        lane.per_request.cache_owner = self
            .cache_events
            .adopt_admission(lane.per_request.cache_owner, admission.cache_owner);
        let mut resume = admission.resume;
        let ticket = admission.ticket;
        let restored = resume.prefix_len / self.page_tokens.max(1);
        if self.kv_pool.is_some() {
            let want = pooled_admission_pages(
                self.page_tokens,
                lane.ids.len(),
                lane.budget,
                restored,
                true,
            );
            self.ensure_live_kv_headroom(want);
        }
        let pool_admission = match self.kv_pool.as_ref() {
            Some(pool) => match kv_pool_lease_growable_request_for(
                pool,
                self.page_tokens,
                lane.ids.len(),
                lane.budget,
                restored,
            ) {
                Ok(admission) => Some(admission),
                Err(error) => {
                    self.prefix_abandon_prelaunch_lane(
                        lane.slot,
                        ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    return Err(anyhow::Error::new(error));
                }
            },
            None => None,
        };
        let mut pool_admission = pool_admission;
        if let Some(admission) = pool_admission.as_mut() {
            self.clear_lease_pages(&mut admission.lease);
        }
        let (pages, lease) = match pool_admission {
            Some(admission) => match self.compose_pool_pages(&resume, admission) {
                Ok((pages, lease)) => (pages, Some(lease)),
                Err(error) => {
                    self.prefix_abandon_prelaunch_lane(
                        lane.slot,
                        ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    return Err(error);
                }
            },
            None => (Vec::new(), None),
        };
        if self.kv_pool.is_none() {
            if let Err(error) = self.lease_admission(
                siblings,
                &lane.ids,
                lane.budget,
                &mut resume,
                self.lane_page_ceiling(lane.slot as usize),
            ) {
                self.prefix_abandon_prelaunch_lane(
                    lane.slot,
                    ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(error);
            }
        }
        lane.resume = resume;
        lane.prefix_ticket = ticket;
        lane.prefix_view = admission.view;
        lane.checkpoint_arm = admission.checkpoint_arm;
        lane.host_origin = admission.host_origin;
        lane.cache_boundary = lane.resume.prefix_len;
        lane.pages = pages;
        lane.pool_lease = lease;
        lane.prefix_tag = 0;
        lane.prefill_cohort = 1;
        Ok(())
    }

    /// Re-stage every joining lane the plan demoted to token zero.
    ///
    /// The ladder is staged before the plan, so the plan can only *decide* the
    /// demotion: each rank's ladder starts at the span its own cache offered,
    /// and a world cannot launch two shapes. This applies the decision before
    /// any rung launches (the plan named no turn for a demoted lane): the hit's
    /// pin, row and window are returned, a fresh miss admission takes the whole
    /// window, and the ladder re-stages from zero. The next boundary's plan
    /// prices the miss ladder's first rung — the two-boundary handshake the
    /// staged-before-plan order forces (`docs/458-plan-work-and-hit-lane.md`).
    ///
    /// The lanes are re-staged against one combined view, exactly as the
    /// boundary's own admission saw them, so a new window cannot overlap a
    /// decoding lane or another joiner's.
    pub(crate) fn apply_planned_restage(
        &mut self,
        work: &crate::launch_plan::StepWork,
        lives: &mut Vec<Live>,
        joining: &mut Vec<Live>,
    ) -> Result<()> {
        if work.restage.is_empty() {
            return Ok(());
        }
        let mut pool: Vec<Live> = std::mem::take(lives);
        pool.append(joining);
        let cohort = pool.len().max(1);
        let mut failed: Option<anyhow::Error> = None;
        let mut index = 0usize;
        while index < pool.len() {
            if !work.restage.contains(&pool[index].slot) {
                index += 1;
                continue;
            }
            // A whole prompt is re-tokenised nowhere and re-leased here: it is
            // the boundary's admission work again, so publish it as progress.
            self.note_plan_progress();
            let lane = pool.remove(index);
            let slot = lane.slot;
            match self.restage_demoted_join(lane, &mut pool, cohort) {
                Ok(lane) => {
                    self.note_world_miss(slot);
                    serve_out!(
                        "[ prefill ] rank {} slot {slot}: the world demoted the join's restore \
                         to token zero; the ladder re-stages and the next plan prices its first \
                         rung",
                        self.rank
                    );
                    pool.insert(index, lane);
                    index += 1;
                }
                Err(failed_lane) => {
                    // Keep the lane in the set: the abort path releases its
                    // fresh ticket and row and answers its socket.
                    let (lane, error) = *failed_lane;
                    pool.insert(index, lane);
                    failed = Some(error);
                    break;
                }
            }
        }
        Self::split_joining(&mut pool, joining);
        *lives = pool;
        match failed {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Demote one joining lane's reserved hit and stage the miss ladder from
    /// token zero. Returns the lane with the error when the fresh admission or
    /// the staging fails, so the caller can keep it for the abort path.
    pub(crate) fn restage_demoted_join(
        &mut self,
        mut lane: Live,
        siblings: &mut [Live],
        cohort: usize,
    ) -> std::result::Result<Live, Box<(Live, anyhow::Error)>> {
        if let Err(error) = self.demote_join_hit(&mut lane, siblings) {
            return Err(Box::new((lane, error)));
        }
        // The refused ladder was staged from the local span and never launched
        // (the plan named no turn for this lane), so dropping it stages nothing
        // over a device read.
        lane.prefill = None;
        let cap = Some(self.admission_prefill_chunk);
        // A CPU replay has no package to stage against; the demotion above is
        // the real admission, and the lane is ready for the next plan.
        #[cfg(test)]
        let staged = if self.scripted.is_some() {
            Ok(true)
        } else {
            let stage_res = if lane.pages.is_empty() {
                self.stage_batch(std::slice::from_mut(&mut lane))
            } else {
                Ok(())
            };
            stage_res.and_then(|()| self.prefill_begin_with_cap(&mut lane, cap, cohort))
        };
        #[cfg(not(test))]
        let staged = {
            let stage_res = if lane.pages.is_empty() {
                self.stage_batch(std::slice::from_mut(&mut lane))
            } else {
                Ok(())
            };
            stage_res.and_then(|()| self.prefill_begin_with_cap(&mut lane, cap, cohort))
        };
        match staged {
            Ok(_) => Ok(lane),
            Err(error) => Err(Box::new((lane, error))),
        }
    }

    /// Turn a joining lane's reserved hit into the miss every rank will run.
    ///
    /// The hit's ticket, source pin, snapshot row and composed page list are
    /// returned exactly as [`Self::demote_wave_hit`] returns a wave lane's. A
    /// fresh miss admission then takes its own row and the slot's next epoch,
    /// and the window is leased for the **whole prompt**: on a pooled boot the
    /// hit's page list was the entry's prefix ids plus a suffix lease, neither
    /// of which is this request's once the restore is refused.
    pub(crate) fn demote_join_hit(&mut self, lane: &mut Live, siblings: &mut [Live]) -> Result<()> {
        self.abandon_world_restore(lane);
        let page_base = lane.resume.page_base;
        let admission = self
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                siblings,
                lane.slot as usize,
                &lane.ids,
                lane.budget,
                lane.streaming,
                lane.reasoning_expected,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane: lane.slot as usize,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base,
                false,
            )
            .map_err(|PrefixNoRow| anyhow::Error::new(SnapshotCapacity))?;
        lane.resume = admission.resume;
        lane.checkpoint_arm = admission.checkpoint_arm;
        lane.host_origin = admission.host_origin;
        lane.prefill_cohort = 1;
        lane.prefix_ticket = admission.ticket;
        lane.per_request.cache_owner = self
            .cache_events
            .adopt_admission(lane.per_request.cache_owner, admission.cache_owner);
        lane.prefix_view = admission.view;
        lane.cache_boundary = 0;
        // The refused attempt's MTP sidecar was built from the hit's restore.
        // The miss re-leases the row and re-stages the ladder, so the old
        // sidecar and its launch count must not survive: `prepare_mtp_lane`
        // rebuilds both if the re-staged lane takes the publisher ladder again.
        // This path is unreachable for a lane whose publisher ladder already
        // launched (`PrefillReport.launched` makes that a typed failure), and
        // is kept so a future eager-ladder shape cannot leave stale state.
        lane.mtp = None;
        lane.mtp_launches = 0;
        // The staged MTP ladder was planned from the hit's resumed row. The
        // miss re-leases the row and stages a new ladder at token zero; a
        // retained frame would launch the restore the world refused.
        lane.mtp_prefill = None;
        // The re-staged prefill is the dense ladder, so the row this request
        // leaves is dense-staged even though the refused hit's plan was
        // speculative.
        lane.state_arm = StateArm::Dense;
        lane.prefix_tag = 0;
        lane.pages.clear();
        lane.pool_lease = None;
        // A hit may have left the device pending page naming the entry's
        // state; the miss plan starts from the fail-closed sentinel.
        lane.pending = -1;
        if self.kv_pool.is_none() {
            let ceiling = self.lane_page_ceiling(lane.slot as usize);
            self.lease_admission(siblings, &lane.ids, lane.budget, &mut lane.resume, ceiling)?;
        } else {
            // The growable pooled lease a hit took reserved only the suffix.
            // The miss owns every prompt page; take the quantum (or the prompt
            // floor) and compose the full window from this rank's pool.
            let restored = 0usize;
            let want = pooled_admission_pages(
                self.page_tokens,
                lane.ids.len(),
                lane.budget,
                restored,
                true,
            );
            self.ensure_live_kv_headroom(want);
            let mut admission = match self.kv_pool.as_ref() {
                Some(pool) => kv_pool_lease_growable_request_for(
                    pool,
                    self.page_tokens,
                    lane.ids.len(),
                    lane.budget,
                    restored,
                )
                .map_err(anyhow::Error::new)?,
                None => unreachable!("the pooled arm"),
            };
            self.clear_lease_pages(&mut admission.lease);
            let (pages, lease) = self.compose_pool_pages(&lane.resume, admission)?;
            lane.pages = pages;
            lane.pool_lease = Some(lease);
        }
        Ok(())
    }

    /// Advance the lanes a continuous boundary admitted, exactly as the step
    /// plan ordered.
    ///
    /// The plan is the only chooser: it names the launches of each selected
    /// joining lane, in order (its class order, its stall budget; a lane's
    /// slice may hold several consecutive rungs) or, when the world has no
    /// decoding lane, the lanes whose whole ladder is this step's work. A rank
    /// never consults its own cursor or cost table. A turn the rank cannot
    /// stage (a missing lane, a window that changed since the report) fails
    /// the step typed before the launch, because a local choice here would
    /// stage a row its peers do not stage.
    pub(crate) fn prefill_joiner_turns(
        &mut self,
        joining: &mut Vec<Live>,
        lives: &mut Vec<Live>,
        plan: &crate::launch_plan::StepPlan,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        if joining.is_empty() {
            // A prepared join can be resident in `lives` while its rank staged
            // no joining ladder (a CPU replay, or a proposal whose staging was
            // skipped). The plan's demotion still applies to that resident
            // lane; without this branch the world would run the hit on the
            // rank that prepared it and the miss on a peer.
            let Some(work) = plan.work.as_ref() else {
                return Ok(());
            };
            if !work.stage_restore.is_empty() {
                self.apply_planned_stage_restore(work, lives, joining)?;
            }
            if work.restage.is_empty() {
                return Ok(());
            }
            if self.step_prefetched() {
                if !lives.is_empty() {
                    self.admission_join_active = true;
                    self.world_join_pending = true;
                    return Ok(());
                }
                self.fence_all_inflight();
            }
            self.apply_planned_restage(work, lives, joining)?;
            return Ok(());
        }
        let Some(work) = plan.work.as_ref() else {
            anyhow::bail!(
                "launch plan: {} joining lanes but no prefill work was planned",
                joining.len()
            );
        };
        // A join fact at this boundary makes the decode step refuse the
        // speculative pipeline (`spec_pipeline_refusal` -> `JoinPending`) and
        // fence the lone lane's staged successor. Do it before any planned
        // rung launches (#998): the successor can never launch at this
        // boundary, so its staged frame is retired before the joiner's rungs
        // rather than after them. The successor holds no Engram ticket
        // (`stage_spec_round` arms none), so no mailbox job of it can hold the
        // joiner's lookahead gather. Fencing first changes no launch:
        // `world_join_pending` is the world's join fact, so every rank drops
        // the same successor.
        if self.world_join_pending && self.spec_staged.is_some() {
            self.abandon_staged_spec_round()?;
        }
        // The plan's all-Ready vote authorises promotion. Publish and stage
        // the returned images now, before the missing-ladder guard below:
        // these lanes become ordinary staged joiners for the next plan and
        // are neither `ready` nor `waiting` in this one. Nothing launches from
        // the promoted span in this boundary.
        self.apply_planned_stage_restore(work, lives, joining)?;
        // A ladder that completed in the drained fast path waited for this
        // boundary's plan. That plan is the first one that could carry a
        // restore/init refusal the ladder read back on one rank; a lane
        // adopted before it could decode and publish a state the world is
        // about to retire. Only a lane the world agrees finished may join
        // `lives`; the plan names those in `work.ready`, and names the lanes
        // still waiting for their own plan in `work.waiting`.
        if joining
            .iter()
            .any(|lane| lane.prefill.is_none() && lane.mtp_prefill.is_none())
        {
            let mut still = Vec::with_capacity(joining.len());
            for lane in joining.drain(..) {
                if lane.prefill.is_some() || lane.mtp_prefill.is_some() {
                    still.push(lane);
                    continue;
                }
                // A held lane applies its fact at its own plan. The peers may
                // already have adopted it, so it is neither in `ready` nor a
                // reason to fail the step.
                if lane.holds_world_fact() {
                    if let Some(held) = self.finish_lane(lane, first_error) {
                        still.push(held);
                    }
                    continue;
                }
                // A lane-local failure is answered by the next step plan, not
                // here: that plan names the one terminal every rank writes
                // (`Lost` replaces the cause on every holder; `Failed` keeps
                // each rank's own typed code). Keeping the lane in `joining`
                // is what makes the plan see it, and no launch uses it in
                // between.
                if self.lane_failure_waits_for_plan(&lane) {
                    still.push(lane);
                    continue;
                }
                // A deferred host return stages no ladder until the plan
                // promotes it (`work.stage_restore`, applied above) or demotes
                // it to the miss path (`work.restage`, applied below). Keep a
                // waiting or demoted sentinel in `joining` so it reaches
                // `apply_planned_restage` (or waits behind a prefetched decode
                // step); it may never fall through to `lives` as a completed
                // prefill.
                if lane.host_return_pending() {
                    if work.restage.contains(&lane.slot) || work.waiting.contains(&lane.slot) {
                        still.push(lane);
                        continue;
                    }
                    anyhow::bail!(
                        "launch plan: slot {} has a pending host restore that the plan neither \
                         promoted, waited on, nor demoted",
                        lane.slot
                    );
                }
                if !work.ready.contains(&lane.slot) {
                    if !work.waiting.contains(&lane.slot) {
                        anyhow::bail!(
                            "launch plan: slot {} finished its prefill on this rank but the world \
                             has not agreed it is ready",
                            lane.slot
                        );
                    }
                    // The plan saw this ladder complete on a rank that held a
                    // world fact (a refused snapshot checkpoint, for example)
                    // and applied the fact above. The peers never held it, so
                    // the wait is the plan's decision, not a rank-local one:
                    // keep the lane joining, and the next plan adopts it once
                    // no rank reports a fact. A refused snapshot costs that
                    // turn's checkpoint, not its answer (docs/405 §1.6).
                    still.push(lane);
                    continue;
                }
                if lane.done {
                    // A fact read by this ladder is carried by the next
                    // boundary's plan, not answered here.
                    if let Some(held) = self.finish_lane(lane, first_error) {
                        still.push(held);
                    }
                } else {
                    lives.push(lane);
                }
            }
            *joining = still;
            if joining.is_empty() {
                // A prepared join is already resident in `lives` (it staged
                // its ladder off the boundary, or a CPU replay has no ladder).
                // The plan can still demote its reserved restore; apply that
                // decision before returning, or the lane would keep the span
                // the world refused.
                if work.restage.is_empty() {
                    return Ok(());
                }
                if self.step_prefetched() {
                    if !lives.is_empty() {
                        self.admission_join_active = true;
                        self.world_join_pending = true;
                        return Ok(());
                    }
                    self.fence_all_inflight();
                }
                self.apply_planned_restage(work, lives, joining)?;
                return Ok(());
            }
        }
        // A prefetched dense successor launched before this boundary already
        // staged the same row, state and sampling inputs a joiner's launch
        // stages, and its copies are stream-ordered while a prefill's are
        // synchronous host copies. It must not be dropped either: the drain
        // launched it with `extra_steps = 1` on a graph that consumes
        // `request_pending_token` (both are `prefetch_dense_successors`
        // invariants), so its sampler has already advanced the device pending
        // page for the live lanes while the host's `Live::pending` is still one
        // step behind. Fencing it here would leave the page naming the discarded
        // step's token, and the next decode would consume that page instead of
        // the host's committed token. Instead, keep the joiners in `joining` for
        // one decode step: the caller's step drains and commits the prefetch,
        // and the next boundary stages the prefills over an idle stream.
        // A queued speculative round is held the same way: it is the live
        // lane's next round and is already on the stream.
        if self.step_prefetched() {
            if !lives.is_empty() {
                // Suppress the drain's own successor prefetch: a join is
                // waiting, and the next boundary must stage its prefill rather
                // than defer again behind a new prefetch.
                self.admission_join_active = true;
                // The deferral is the plan's restage behind a world-voted
                // successor, so every rank takes it.
                self.world_join_pending = true;
                return Ok(());
            }
            // No live lane reads this launch, so no later decode can consume a
            // row it wrote; release it before the prefill's host copies stage
            // over the same inputs.
            self.fence_all_inflight();
        }
        // The world refused a join's restore: the plan's prefix for it is zero
        // while each rank's staged ladder starts at its own reserved span. No
        // rung has launched (the plan named no turn for it), so the demotion is
        // safe here: the hit is returned, the miss is re-admitted, and the
        // ladder re-stages from zero. The **next** plan prices the miss
        // ladder's first rung — the two-boundary handshake the
        // staged-before-plan order forces.
        self.apply_planned_restage(work, lives, joining)?;
        if work.drained {
            return self.prefill_joining_drained(joining, work, first_error);
        }
        // The plan's turns are the complete launch list, in launch order. Take
        // each lane by its slot; the joining vector is not a stable index
        // across ranks after a lane completes.
        let cross_rank = self.world && self.rank_world().is_some_and(|world| world.degree() > 1);
        let mut advanced: Vec<i64> = Vec::with_capacity(work.prefill.len());
        if self.prefill_batch != PrefillBatch::Off
            && !self.prefill_batches.is_empty()
            && work.prefill.len() >= 2
        {
            self.run_planned_prefill_turns(joining, work, cross_rank, &mut advanced)?;
        } else {
            let mut turn_idx = 0usize;
            while turn_idx < work.prefill.len() {
                let slot = work.prefill[turn_idx].slot;
                let mut run_end = turn_idx + 1;
                while run_end < work.prefill.len() && work.prefill[run_end].slot == slot {
                    run_end += 1;
                }
                self.run_planned_serial_prefill_run(
                    joining,
                    &work.prefill[turn_idx..run_end],
                    work.budget.runnable_joiners,
                    cross_rank,
                    &mut advanced,
                )?;
                turn_idx = run_end;
            }
        }
        // A lane that finished its ladder on the one rung it launched here
        // (its only turn, or the first turn of a slice the ladder ended)
        // joins `lives` or is answered now, as on a boundary that planned
        // that rung alone: the plan ordered the same turn on every rank, so
        // every rank reaches the same completion. A fact read on this turn
        // stays in `joining` for the next plan.
        //
        // A lane that finished after several rungs of a slice stays in
        // `joining`, as a ladder the drained path ran whole does. A slice can
        // run a state transfer (the ladder's restore or init, or the snapshot
        // before its tail) behind this boundary's plan, so the next plan is
        // the first that can carry a refusal one rank read back; a lane
        // adopted before it would decode a state the world is about to
        // retire. That plan names the lane `ready`, `waiting` or retired.
        let sliced = |slot: i64| advanced.iter().filter(|ran| **ran == slot).count() > 1;
        let mut completed: Vec<i64> = Vec::new();
        for &slot in &advanced {
            if !sliced(slot)
                && !completed.contains(&slot)
                && joining.iter().any(|lane| {
                    lane.slot == slot && lane.prefill.is_none() && lane.mtp_prefill.is_none()
                })
            {
                completed.push(slot);
            }
        }
        if !completed.is_empty() {
            let mut lanes: Vec<Option<Live>> =
                std::mem::take(joining).into_iter().map(Some).collect();
            let mut finished = Vec::with_capacity(completed.len());
            for slot in completed {
                if let Some(index) = lanes
                    .iter()
                    .position(|lane| lane.as_ref().is_some_and(|lane| lane.slot == slot))
                {
                    if let Some(lane) = lanes[index].take() {
                        finished.push(lane);
                    }
                }
            }
            *joining = lanes.into_iter().flatten().collect();
            for lane in finished {
                if self.lane_failure_waits_for_plan(&lane) {
                    // A lane-local failure read after this boundary's plan
                    // stays in the joining set for the next one, which names
                    // the terminal every rank writes.
                    joining.push(lane);
                } else if lane.done {
                    // The fact was read after this boundary's plan, so the
                    // lane stays in the joining set for the next plan.
                    if let Some(held) = self.finish_lane(lane, first_error) {
                        joining.push(held);
                    }
                } else {
                    lives.push(lane);
                }
            }
        }
        // Every survivor must be one the plan advanced or one it agreed is
        // ready. A lane in neither set would wait forever: the next plan sees
        // the same rung and would not name it either.
        for lane in joining.iter() {
            if lane.holds_world_fact() || self.lane_failure_waits_for_plan(lane) {
                continue;
            }
            let planned = work.prefill.iter().any(|turn| turn.slot == lane.slot);
            let ready = work.ready.contains(&lane.slot);
            // A lane the plan classified but did not select is waiting for a
            // later step's budget; that is the plan's choice, not a stall. A
            // lane the plan demoted was re-staged above and waits for the next
            // plan to price its first rung. A completed lane the plan names as
            // waiting had its world fact applied above and is adopted by the
            // next plan; the plan's `waiting` list is what distinguishes that
            // from a lane the world never agreed.
            let priced = work.classes.contains_key(&lane.slot);
            let restaging = work.restage.contains(&lane.slot);
            let waiting = work.waiting.contains(&lane.slot);
            if !planned && !ready && !priced && !restaging && !waiting {
                anyhow::bail!(
                    "launch plan: joining slot {} is neither advanced nor ready; the step \
                     would stall",
                    lane.slot
                );
            }
        }
        Ok(())
    }

    /// Execute one contiguous run of planned serial prefill turns targeting the
    /// same joining `slot`. When two or more consecutive turns target a dense
    /// ladder on a live non-deterministic device boot, routes them through
    /// depth-2 event-fenced slice pipelining (`drain_dense_prefill_slice`),
    /// draining synchronously on the slice's final turn before yielding to
    /// decode; single turns, CPU replays, and `--deterministic` take the exact
    /// per-turn serial `prefill_step` path.
    pub(super) fn run_planned_serial_prefill_run(
        &mut self,
        joining: &mut [Live],
        turns: &[crate::launch_plan::PrefillTurn],
        runnable_joiners: usize,
        cross_rank: bool,
        advanced: &mut Vec<i64>,
    ) -> Result<()> {
        let Some(first) = turns.first() else {
            return Ok(());
        };
        let Some(index) = joining.iter().position(|lane| lane.slot == first.slot) else {
            anyhow::bail!(
                "launch plan: prefill turn for slot {} but this rank does not stage it",
                first.slot
            );
        };
        if turns.len() >= 2
            && self.s.session.is_some()
            && !self.deterministic
            && !joining[index].restore_refused()
        {
            if joining[index].mtp_prefill.is_some() {
                return self.drain_mtp_prefill_slice(
                    &mut joining[index],
                    turns,
                    runnable_joiners,
                    cross_rank,
                    advanced,
                );
            }
            if joining[index].prefill.is_some() {
                return self.drain_dense_prefill_slice(
                    &mut joining[index],
                    turns,
                    runnable_joiners,
                    cross_rank,
                    advanced,
                );
            }
        }
        for turn in turns {
            let staged = if let Some(state) = joining[index].mtp_prefill.as_ref() {
                state.reports.get(state.next)
            } else {
                joining[index]
                    .prefill
                    .as_ref()
                    .and_then(|state| state.reports.get(state.next))
            };
            let staged = staged.map(|r| (r.prompt_start, r.prompt_end));
            if staged != Some((turn.start, turn.end)) {
                if advanced.contains(&turn.slot) && (staged.is_none() || !cross_rank) {
                    continue;
                }
                anyhow::bail!(
                    "launch plan: slot {} plans prefill window [{}, {}) but this rank staged \
                     {staged:?}",
                    turn.slot,
                    turn.start,
                    turn.end
                );
            }
            #[cfg(test)]
            self.prefill_turns.push(turn.slot);
            // The lookahead's ledger, frames and plane are one per package, not
            // one per lane, and this ladder advances a planned slice per
            // boundary with decode steps between slices. Clearing `whole_ladder`
            // selects the deferred arm (host gather, frame copy at the rung's
            // own launch) across boundaries (`docs/492` §7).
            if let Some(state) = joining[index].prefill.as_mut() {
                state.whole_ladder = false;
            }
            if let Some(state) = joining[index].mtp_prefill.as_mut() {
                state.whole_ladder = false;
            }
            let timing = &mut joining[index].per_request;
            if timing.join_runnable == 0 {
                timing.join_runnable = runnable_joiners;
            }
            self.prefill_step(&mut joining[index])?;
            advanced.push(turn.slot);
        }
        Ok(())
    }

    /// The drained fast path: no lane is decoding, so every joining lane the
    /// plan lists runs its stored ladder whole, in the plan's launch order.
    /// This mirrors a wave's `prepare_live` and is what keeps a drained
    /// continuous server from paying one boundary per prefill chunk.
    ///
    /// A lane whose ladder was already complete is decided before this branch:
    /// `prefill_joiner_turns` adopts it, finishes it, or — when the plan names
    /// it `waiting` — keeps it in `joining`. Such a lane is in no
    /// `work.prefill` turn here, so this function leaves it joining for the
    /// next plan; the drained and the steady-state paths therefore make the
    /// same decision for the same state. A lane that completes inside this run
    /// also stays in `joining` for the next plan, exactly as above.
    pub(crate) fn prefill_joining_drained(
        &mut self,
        joining: &mut [Live],
        work: &crate::launch_plan::StepWork,
        _first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        // Every stored ladder runs whole, but a completed lane stays in
        // `joining`. The next boundary's step plan is the first plan that can
        // carry a restore/init refusal this ladder read back on one rank, and
        // a lane adopted before it would decode (and publish) a state the
        // world is about to retire while its peers answer the retirement.
        // `prefill_joiner_turns` adopts the completed lanes after that plan.
        if self.prefill_batch != PrefillBatch::Off
            && !self.prefill_batches.is_empty()
            && work.prefill.len() >= 2
        {
            return self.run_drained_prefill_cohorts(joining, work);
        }
        for turn in &work.prefill {
            let Some(index) = joining.iter().position(|lane| lane.slot == turn.slot) else {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank does not stage it",
                    turn.slot
                );
            };
            // A lane this plan lists has a rung here; one that completed on an
            // earlier boundary is `ready` instead and is adopted after the
            // plan.
            if joining[index].prefill.is_none() && joining[index].mtp_prefill.is_none() {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank has no rung left",
                    turn.slot
                );
            }
            #[cfg(test)]
            self.prefill_turns.push(turn.slot);
            if self.s.session.is_some() && !self.deterministic {
                // No decode step can interleave during a drained prefill burst:
                // re-enable `whole_ladder` in case an earlier non-drained
                // boundary cleared it before active decoders finished, so
                // `drain_staged_prefill_ladder` uses depth-2 event-fenced
                // pipelining across all remaining chunks (MTP and dense).
                if let Some(state) = joining[index].prefill.as_mut() {
                    state.whole_ladder = true;
                }
                if let Some(state) = joining[index].mtp_prefill.as_mut() {
                    state.whole_ladder = true;
                }
            }
            self.drain_staged_prefill_ladder(&mut joining[index])?;
        }
        Ok(())
    }

    /// Several requests that arrived together: prefill each, decode them as one batch,
    /// then answer each on its own socket.
    ///
    /// Anything that is not a completions POST - `/v1/models`, an image
    /// request, a tokenized-elsewhere prompt - takes the single path. A GET runs
    /// inline in arrival order; a POST that arrives behind an admitted lane waits
    /// for those lanes to drain first, because their admission-only prefix pins
    /// would make its page-0 cache drop answer `503 page_lease_busy`. A batch
    /// therefore never changes what those rows return, only when a media POST
    /// among them starts.
    /// The mid-wave admission seam: adopt a lane into the live set, never
    /// answer it.
    ///
    /// The lane is **never** finished here, even when its prefill already
    /// produced its last token. The boundary's step plan is the world's first
    /// chance to agree on this lane: a refused init/restore row or a lane one
    /// rank finished is retired on every rank at that plan, and the post-plan
    /// block answers it with the rank-independent bytes. Finishing it at
    /// admission answered this rank's socket while its peers answered the
    /// retirement (reviews 3180/3181). `first_error` is kept in the signature
    /// because the seam may answer a lane only through the post-plan block.
    pub(crate) fn settle_mid_wave_lane(
        &mut self,
        lane: Live,
        lives: &mut Vec<Live>,
        _first_error: &mut Option<anyhow::Error>,
    ) {
        lives.push(lane);
    }
}

/// Remove an admitted resident lane from `lives` in O(1) when it sits at the
/// monotonic `resident_cursor` (preserving exact `take_admitted_lane` error
/// semantics and falling back to a full scan otherwise).
fn take_resident_at_cursor(
    lives: &mut Vec<Live>,
    slot: i64,
    resident_cursor: &mut usize,
) -> anyhow::Result<Live> {
    if lives
        .get(*resident_cursor)
        .is_some_and(|lane| lane.slot == slot)
    {
        return Ok(lives.remove(*resident_cursor));
    }
    let lane = take_admitted_lane(lives, slot)?;
    *resident_cursor = (*resident_cursor).min(lives.len());
    Ok(lane)
}

/// Bitset storage backing [`OccupiedSlotTracker`]: inline `[u64; 8]` avoids
/// heap allocation up to `max_batch <= 512`, scaling to a compact `Vec<u64>`
/// for wider batches (`C1024+`).
enum OccupiedSlotBits {
    Inline([u64; 8]),
    Heap(Vec<u64>),
}

impl OccupiedSlotBits {
    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(arr) => arr,
            Self::Heap(vec) => vec,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(arr) => arr,
            Self::Heap(vec) => vec,
        }
    }
}

/// Monotonic occupied-slot tracker for the push-only admission loop inside
/// `continuous_boundary`. Replaces repeated `O(B * L)` `free_slot_for_lanes`
/// and `O(L)` `lives.iter().any` scans with amortized `O(1)` bitset queries.
struct OccupiedSlotTracker {
    max_batch: usize,
    bits: OccupiedSlotBits,
    next_free: usize,
    has_out_of_range: bool,
}

impl OccupiedSlotTracker {
    fn from_lives(lives: &[Live], max_batch: usize) -> Self {
        let bits = if max_batch <= 512 {
            OccupiedSlotBits::Inline([0u64; 8])
        } else {
            OccupiedSlotBits::Heap(vec![0u64; max_batch.div_ceil(64)])
        };
        let mut tracker = Self {
            max_batch,
            bits,
            next_free: 0,
            has_out_of_range: false,
        };
        for lane in lives {
            tracker.mark_occupied(lane.slot);
        }
        tracker
    }

    #[inline]
    fn mark_occupied(&mut self, slot: i64) {
        if let Ok(idx) = usize::try_from(slot) {
            if idx < self.max_batch {
                let words = self.bits.words_mut();
                words[idx >> 6] |= 1u64 << (idx & 63);
                return;
            }
        }
        self.has_out_of_range = true;
    }

    #[inline]
    fn is_occupied(&self, slot: i64, lives: &[Live]) -> bool {
        if let Ok(idx) = usize::try_from(slot) {
            if idx < self.max_batch {
                return (self.bits.words()[idx >> 6] & (1u64 << (idx & 63))) != 0;
            }
        }
        self.has_out_of_range && lives.iter().any(|live| live.slot == slot)
    }

    #[inline]
    fn next_free_slot(&mut self) -> Option<usize> {
        if self.next_free >= self.max_batch {
            return None;
        }
        let words = self.bits.words();
        let word_limit = self.max_batch.div_ceil(64);
        let mut word_idx = self.next_free >> 6;
        let bit_off = self.next_free & 63;
        while word_idx < word_limit {
            let mut w = words[word_idx];
            if word_idx == (self.next_free >> 6) && bit_off != 0 {
                w |= (1u64 << bit_off) - 1;
            }
            let inverted = !w;
            if inverted != 0 {
                let cand = (word_idx << 6) + inverted.trailing_zeros() as usize;
                if cand < self.max_batch {
                    self.next_free = cand;
                    return Some(cand);
                }
                self.next_free = self.max_batch;
                return None;
            }
            word_idx += 1;
        }
        self.next_free = self.max_batch;
        None
    }
}

/// Extract the first entry matching each key in `keys` from `items` in
/// `O(|items| + |keys|)`, preserving exact order of remaining entries.
fn extract_admitted_from_vec<T>(
    items: &mut Vec<T>,
    keys: &[crate::continuous::LaneKey],
    key_of: impl Fn(&T) -> Option<crate::continuous::LaneKey>,
) -> Vec<Option<T>> {
    let mut out: Vec<Option<T>> = (0..keys.len()).map(|_| None).collect();
    if items.is_empty() || keys.is_empty() {
        return out;
    }
    if keys.len() <= 4 {
        for (idx, &target) in keys.iter().enumerate() {
            if let Some(pos) = items.iter().position(|item| key_of(item) == Some(target)) {
                out[idx] = Some(items.remove(pos));
            }
        }
        return out;
    }
    let mut index_by_key: std::collections::HashMap<crate::continuous::LaneKey, usize> =
        std::collections::HashMap::with_capacity(keys.len());
    for (idx, &key) in keys.iter().enumerate() {
        index_by_key.entry(key).or_insert(idx);
    }
    if index_by_key.len() < keys.len() {
        for (idx, &target) in keys.iter().enumerate() {
            if let Some(pos) = items.iter().position(|item| key_of(item) == Some(target)) {
                out[idx] = Some(items.remove(pos));
            }
        }
        return out;
    }
    let drained = std::mem::take(items);
    let mut kept = Vec::with_capacity(drained.len());
    for item in drained {
        if let Some(key) = key_of(&item) {
            if let Some(&idx) = index_by_key.get(&key) {
                if out[idx].is_none() {
                    out[idx] = Some(item);
                    continue;
                }
            }
        }
        kept.push(item);
    }
    *items = kept;
    out
}

/// Extract the first entry matching each unskipped key in `keys` from `items`
/// in `O(|items| + |keys|)`, preserving exact FIFO order of remaining entries.
fn extract_admitted_from_deque<T>(
    items: &mut std::collections::VecDeque<T>,
    keys: &[crate::continuous::LaneKey],
    skip: &[bool],
    key_of: impl Fn(&T) -> Option<crate::continuous::LaneKey>,
) -> Vec<Option<T>> {
    let mut out: Vec<Option<T>> = (0..keys.len()).map(|_| None).collect();
    if items.is_empty() || keys.is_empty() {
        return out;
    }
    let needed = skip.iter().filter(|&&s| !s).count();
    if needed == 0 {
        return out;
    }
    if needed <= 4 {
        for (idx, &target) in keys.iter().enumerate() {
            if skip[idx] {
                continue;
            }
            if let Some(pos) = items.iter().position(|item| key_of(item) == Some(target)) {
                out[idx] = items.remove(pos);
            }
        }
        return out;
    }
    let mut index_by_key: std::collections::HashMap<crate::continuous::LaneKey, usize> =
        std::collections::HashMap::with_capacity(needed);
    for (idx, &key) in keys.iter().enumerate() {
        if !skip[idx] {
            index_by_key.entry(key).or_insert(idx);
        }
    }
    if index_by_key.len() < needed {
        for (idx, &target) in keys.iter().enumerate() {
            if skip[idx] {
                continue;
            }
            if let Some(pos) = items.iter().position(|item| key_of(item) == Some(target)) {
                out[idx] = items.remove(pos);
            }
        }
        return out;
    }
    let drained = std::mem::take(items);
    let mut kept = std::collections::VecDeque::with_capacity(drained.len().saturating_sub(needed));
    for item in drained {
        if let Some(key) = key_of(&item) {
            if let Some(&idx) = index_by_key.get(&key) {
                if out[idx].is_none() {
                    out[idx] = Some(item);
                    continue;
                }
            }
        }
        kept.push_back(item);
    }
    *items = kept;
    out
}

/// Count unoccupied slots in `0..max_batch` in O(lives + max_batch/64) with
/// zero heap allocation up to 512 slots (`u64` fast path for `<= 64`,
/// `[u64; 8]` for `<= 512`, and a compact `Vec<u64>` bitset above 512),
/// avoiding an O(max_batch * lives) nested scan on wide waves (`C1024+`).
#[inline]
fn count_free_slots(max_batch: usize, lives: &[Live]) -> usize {
    if max_batch <= 64 {
        let mut occupied = 0u64;
        for lane in lives {
            if let Ok(slot) = usize::try_from(lane.slot) {
                if slot < max_batch {
                    occupied |= 1u64 << slot;
                }
            }
        }
        max_batch.saturating_sub(occupied.count_ones() as usize)
    } else if max_batch <= 512 {
        let mut occupied = [0u64; 8];
        for lane in lives {
            if let Ok(slot) = usize::try_from(lane.slot) {
                if slot < max_batch {
                    occupied[slot >> 6] |= 1u64 << (slot & 63);
                }
            }
        }
        let used: usize = occupied.iter().map(|w| w.count_ones() as usize).sum();
        max_batch.saturating_sub(used)
    } else {
        let mut occupied = vec![0u64; max_batch.div_ceil(64)];
        for lane in lives {
            if let Ok(slot) = usize::try_from(lane.slot) {
                if slot < max_batch {
                    occupied[slot >> 6] |= 1u64 << (slot & 63);
                }
            }
        }
        let used: usize = occupied.iter().map(|w| w.count_ones() as usize).sum();
        max_batch.saturating_sub(used)
    }
}

#[cfg(test)]
mod free_slot_count_tests {
    use super::*;

    #[test]
    fn count_free_slots_matches_reference_across_64_512_and_overflow() {
        let reference = |max_batch: usize, slots: &[i64]| -> usize {
            (0..max_batch)
                .filter(|slot| !slots.contains(&(*slot as i64)))
                .count()
        };
        let make_lives = |slots: &[i64]| -> Vec<Live> {
            slots
                .iter()
                .map(|&slot| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    let mut lane = crate::serve::tests::test_live(tx);
                    lane.slot = slot;
                    lane
                })
                .collect()
        };
        for max_batch in [1usize, 64, 65, 128, 256, 512, 520] {
            let slots: Vec<i64> = vec![
                -1,
                0,
                1,
                63,
                64,
                127,
                128,
                255,
                256,
                511,
                511, // duplicate must only count once
                512,
                max_batch as i64,
            ];
            let lives = make_lives(&slots);
            assert_eq!(
                count_free_slots(max_batch, &lives),
                reference(max_batch, &slots),
                "max_batch={max_batch}"
            );
        }
    }

    #[test]
    fn mtp_prefill_slice_pipelines_interior_rungs_and_drains_terminal_and_special_rungs() {
        use super::super::prefill::pipeline::{
            can_pipeline_prefill_rung, is_state_transfer_graph, plan_slice_turn,
            PrefillPipelineEligibility, SliceTurnPlan,
        };
        use crate::contract_stage::kind;

        let graphs = vec![
            ember_core::GraphContract {
                name: "init1".into(),
                kind: kind::INIT,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            },
            ember_core::GraphContract {
                name: "prefill4096".into(),
                kind: kind::PREFILL,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            },
            ember_core::GraphContract {
                name: "terminal_prefill4096".into(),
                kind: kind::TERMINAL_PREFILL,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            },
            ember_core::GraphContract {
                name: "snapshot1".into(),
                kind: kind::SNAPSHOT,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            },
        ];

        // 10-rung MTP ladder: init, 7 interior prefill4096, terminal_prefill4096 (last_prefill=8), snapshot1.
        let ladder: [(&str, bool); 10] = [
            ("init1", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("prefill4096", false),
            ("terminal_prefill4096", true),
            ("snapshot1", false),
        ];
        let last_prefill = 8usize;

        let eval_slice = |start_k: usize, slice_len: usize, mismatch_at: Option<usize>| {
            let mut pipelined = Vec::with_capacity(slice_len);
            let mut staged_engram = Vec::with_capacity(slice_len);
            for turn_idx in 0..slice_len {
                let k = start_k + turn_idx;
                let (graph, sample) = ladder[k];
                let next_matches = turn_idx + 1 < slice_len && mismatch_at != Some(turn_idx);
                let mode = plan_slice_turn(turn_idx, slice_len, next_matches);
                let elig = PrefillPipelineEligibility {
                    deterministic: false,
                    has_session: true,
                    whole_ladder: mode.allow_pipeline,
                    state_write_enabled: false,
                    has_next_rung: k + 1 < ladder.len(),
                    is_sampling: k == last_prefill || sample,
                    is_state_transfer: is_state_transfer_graph(&graphs, graph),
                    has_events: true,
                    alt_upload_unsynced: false,
                    next_engram_unarmed: false,
                    shutdown_requested: false,
                    next_blocks_overlap: false,
                };
                pipelined.push(can_pipeline_prefill_rung(&elig));
                staged_engram.push(mode.arm_staged_engram);
            }
            (pipelined, staged_engram)
        };

        // Slice 0: [init, p0, p1, p2] -> init syncs; p0 & p1 pipeline; p2 drains with Deferred Engram.
        let (p0, s0) = eval_slice(0, 4, None);
        assert_eq!(p0, vec![false, true, true, false]);
        assert_eq!(s0, vec![true, true, true, false]);

        // Slice 1: [p3, p4, p5, p6, term, snap] -> p3..p6 pipeline; term & snap drain synchronously.
        let (p1, s1) = eval_slice(4, 6, None);
        assert_eq!(p1, vec![true, true, true, true, false, false]);
        assert_eq!(s1, vec![true, true, true, true, true, false]);

        // Mismatched next turn forces serial drain & Deferred Engram on the preceding turn.
        let (pm, sm) = eval_slice(1, 4, Some(1));
        assert_eq!(pm, vec![true, false, true, false]);
        assert_eq!(sm, vec![true, false, true, false]);

        // Refused restore always forces serial mode with Deferred Engram.
        assert_eq!(
            SliceTurnPlan::serial(false),
            SliceTurnPlan {
                allow_pipeline: false,
                arm_staged_engram: false,
            }
        );
    }

    #[test]
    fn drain_mtp_prefill_slice_advances_partial_and_final_slices_and_refuses_window_mismatch() {
        use crate::launch_plan::{LaneClass, PrefillTurn};
        use crate::serve::tests::{pair, replay_serving, test_live};
        use std::sync::Arc;

        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model.vocabulary = 248_320;
        let mut live = test_live(pair().0);
        live.slot = 0;
        live.state_slot = 1;
        live.streaming = false;
        live.ids = Arc::new(vec![7u32; 3584]);
        live.budget = 64;

        let mk_report = |graph: &str, start: usize, end: usize, sample: bool, seq: i64| {
            crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: end.saturating_sub(start) * 4,
                skipped: Vec::new(),
                sample,
                pending_input: false,
                prompt_start: start,
                prompt_end: end,
                frame: (seq as usize) % 2,
                sequence: seq,
                boundary: None,
            }
        };
        let reports = vec![
            mk_report("init1", 0, 0, false, 1),
            mk_report("prefill1024", 0, 1024, false, 2),
            mk_report("prefill1024", 1024, 2048, false, 3),
            mk_report("prefill1024", 2048, 3072, false, 4),
            mk_report("terminal_prefill512", 3072, 3584, true, 5),
        ];
        let last_prefill = reports.len() - 1;
        let engram_rows = vec![0; reports.len()];
        live.mtp_prefill = Some(Box::new(MtpPrefillState {
            frame: ember_core::Frame {
                writes: Vec::new(),
                host: Vec::new(),
                launch_streams: Vec::new(),
                launches: reports.len(),
                unresolved: Vec::new(),
            },
            local_launches: Default::default(),
            reports,
            next: 0,
            last_prefill,
            resume: live.resume,
            slot: 0,
            state_slot: 1,
            execution_rows: 8,
            prompt_len: live.ids.len(),
            budget: live.budget,
            eos: live.eos,
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows,
            prearmed: None,
            whole_ladder: true,
            cohort: 4,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));

        let mk_turn = |start: usize, end: usize| PrefillTurn {
            slot: 0,
            start,
            end,
            tokens: end.saturating_sub(start),
            cost_us: 100,
            class: LaneClass::Cold,
        };

        // Boundary 1: 3-turn partial slice leaves remaining 2 rungs with `whole_ladder == false`.
        let slice1 = [mk_turn(0, 0), mk_turn(0, 1024), mk_turn(1024, 2048)];
        let mut advanced = Vec::new();
        serving
            .drain_mtp_prefill_slice(&mut live, &slice1, 4, true, &mut advanced)
            .expect("partial MTP slice succeeds");
        assert_eq!(advanced, vec![0, 0, 0]);
        assert_eq!(serving.prefill_turns, vec![0, 0, 0]);
        assert_eq!(live.per_request.join_runnable, 4);
        assert!(live.mtp.is_none());
        let st = live.mtp_prefill.as_ref().expect("remaining rungs staged");
        assert_eq!(st.next, 3);
        assert!(
            !st.whole_ladder,
            "cross-boundary slice must keep whole_ladder false"
        );

        // Mismatched planned window on cross-rank boundary fails closed without advancing `next`.
        let bad = [mk_turn(9999, 10000)];
        let err = serving
            .drain_mtp_prefill_slice(&mut live, &bad, 4, true, &mut Vec::new())
            .expect_err("mismatched window refused");
        assert!(
            format!("{err:#}").contains("plans prefill window [9999, 10000)"),
            "{err:#}"
        );
        assert_eq!(live.mtp_prefill.as_ref().unwrap().next, 3);

        // Boundary 2: final 2-turn slice finishes the ladder and installs the MTP sidecar.
        let slice2 = [mk_turn(2048, 3072), mk_turn(3072, 3584)];
        serving
            .drain_mtp_prefill_slice(&mut live, &slice2, 4, true, &mut advanced)
            .expect("final MTP slice succeeds");
        assert_eq!(advanced, vec![0, 0, 0, 0, 0]);
        assert!(live.mtp_prefill.is_none(), "ladder finished");
        assert!(live.mtp.is_some(), "MTP sidecar installed");
        assert!(live.per_request.prefill_measured);
    }

    #[test]
    fn occupied_slot_tracker_and_batch_extract_randomized_differential_parity() {
        use std::collections::VecDeque;

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        // 1. OccupiedSlotTracker parity vs free_slot_for_lanes + lives.iter().any
        //    across inline (<=512) and heap (>512) max_batch, including negative and
        //    out-of-range slots.
        let mut rng = SplitMix64(0xabcd_1234_5678_9ef0);
        for max_batch in [1usize, 64, 65, 512, 513, 1024] {
            let init_count = (max_batch / 8).clamp(1, 48);
            let mut lives: Vec<Live> = (0..init_count)
                .map(|i| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    let mut lane = crate::serve::tests::test_live(tx);
                    lane.slot = if i == 0 {
                        -1
                    } else if i == 1 {
                        max_batch as i64 + 7
                    } else {
                        (rng.next() as usize % max_batch) as i64
                    };
                    lane
                })
                .collect();
            let mut tracker = OccupiedSlotTracker::from_lives(&lives, max_batch);
            for probe in [
                -1i64,
                0,
                1,
                63,
                64,
                max_batch as i64 - 1,
                max_batch as i64 + 7,
            ] {
                assert_eq!(
                    tracker.is_occupied(probe, &lives),
                    lives.iter().any(|l| l.slot == probe),
                    "is_occupied mismatch max_batch={max_batch} probe={probe}"
                );
            }
            for step in 0..32usize {
                let got_next = tracker.next_free_slot();
                let want_next = free_slot_for_lanes(&lives, max_batch);
                assert_eq!(
                    got_next, want_next,
                    "next_free_slot mismatch max_batch={max_batch} step={step}"
                );
                // Calling next_free_slot without mark_occupied must be idempotent.
                assert_eq!(tracker.next_free_slot(), want_next);
                if let Some(s) = got_next {
                    if step % 3 != 0 {
                        let (tx, _rx) = crate::serve::tests::pair();
                        let mut lane = crate::serve::tests::test_live(tx);
                        lane.slot = s as i64;
                        lives.push(lane);
                        tracker.mark_occupied(s as i64);
                    }
                }
            }
        }

        // 2. count_free_slots parity at C1024 (heap bitset branch) including duplicates and OOB.
        {
            let slots: Vec<i64> = vec![-2, 0, 63, 64, 511, 512, 777, 777, 1023, 1024, 2048];
            let lives: Vec<Live> = slots
                .iter()
                .map(|&s| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    let mut lane = crate::serve::tests::test_live(tx);
                    lane.slot = s;
                    lane
                })
                .collect();
            let reference = (0..1024usize)
                .filter(|s| !slots.contains(&(*s as i64)))
                .count();
            assert_eq!(count_free_slots(1024, &lives), reference);
        }

        // 3. extract_admitted_from_vec & extract_admitted_from_deque parity vs legacy
        //    `.iter().position().remove()` across small, large, missing, skipped, and
        //    duplicate-key edge cases.
        for trial in 0..300usize {
            let n_items = (rng.next() % 48) as usize;
            let n_keys = (rng.next() % 24) as usize;
            let items_init: Vec<(Option<crate::continuous::LaneKey>, usize)> = (0..n_items)
                .map(|i| {
                    let k = if rng.next().is_multiple_of(6) {
                        None
                    } else {
                        Some(crate::continuous::LaneKey::new(
                            1 + (rng.next() % 4),
                            (rng.next() % 10) as usize,
                        ))
                    };
                    (k, i)
                })
                .collect();
            let keys: Vec<crate::continuous::LaneKey> = (0..n_keys)
                .map(|_| {
                    crate::continuous::LaneKey::new(
                        1 + (rng.next() % 4),
                        (rng.next() % 12) as usize,
                    )
                })
                .collect();
            let skip: Vec<bool> = (0..n_keys).map(|_| rng.next().is_multiple_of(4)).collect();

            // Vec extraction parity
            let mut got_vec = items_init.clone();
            let mut want_vec = items_init.clone();
            let got_out = extract_admitted_from_vec(&mut got_vec, &keys, |&(k, _)| k);
            let mut want_out = Vec::with_capacity(keys.len());
            for &k in &keys {
                if let Some(pos) = want_vec.iter().position(|&(ik, _)| ik == Some(k)) {
                    want_out.push(Some(want_vec.remove(pos)));
                } else {
                    want_out.push(None);
                }
            }
            assert_eq!(got_out, want_out, "vec extract mismatch trial={trial}");
            assert_eq!(got_vec, want_vec, "vec remainder mismatch trial={trial}");

            // VecDeque extraction parity (with skip mask)
            let mut got_deq: VecDeque<_> = items_init.iter().copied().collect();
            let mut want_deq: VecDeque<_> = items_init.iter().copied().collect();
            let got_dout = extract_admitted_from_deque(&mut got_deq, &keys, &skip, |&(k, _)| k);
            let mut want_dout = Vec::with_capacity(keys.len());
            for (idx, &k) in keys.iter().enumerate() {
                if skip[idx] {
                    want_dout.push(None);
                } else if let Some(pos) = want_deq.iter().position(|&(ik, _)| ik == Some(k)) {
                    want_dout.push(want_deq.remove(pos));
                } else {
                    want_dout.push(None);
                }
            }
            assert_eq!(got_dout, want_dout, "deque extract mismatch trial={trial}");
            assert_eq!(got_deq, want_deq, "deque remainder mismatch trial={trial}");
        }
    }

    /// Host-specific, non-gating CPU microbenchmark for `count_free_slots` at `C1024`,
    /// per-boundary slot allocation (`C512`), and batch `held` queue extraction (`C512`).
    #[test]
    #[ignore = "host-specific non-gating CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_serve_continuous_slot_and_held_ab() {
        use std::collections::VecDeque;
        use std::time::Instant;

        // 1. count_free_slots at C1024 with 384 occupied lanes (<= 384 FDs).
        {
            let lives_1024: Vec<Live> = (0..384i64)
                .map(|i| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    let mut lane = crate::serve::tests::test_live(tx);
                    lane.slot = (i * 8) / 3;
                    lane
                })
                .collect();
            let t0 = Instant::now();
            let mut crc_cnt = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..2000 {
                let free = count_free_slots(1024, &lives_1024);
                crc_cnt = crc_cnt.wrapping_mul(0x1000_0000_01b3) ^ free as u64;
            }
            let cnt_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "BENCH count_free_slots_c1024: {cnt_ms:.3} ms (2000 iters, crc=0x{crc_cnt:016x})"
            );
        }

        // 2. Per-boundary slot selection for 128 admissions into 256/512 occupied lives (384 FDs total).
        {
            let mut lives: Vec<Live> = (0..256i64)
                .map(|i| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    let mut lane = crate::serve::tests::test_live(tx);
                    lane.slot = i * 2;
                    lane
                })
                .collect();
            let mut incoming: Vec<Live> = (0..128)
                .map(|_| {
                    let (tx, _rx) = crate::serve::tests::pair();
                    crate::serve::tests::test_live(tx)
                })
                .collect();
            let t1 = Instant::now();
            let mut crc_slot = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..300 {
                let mut tracker = OccupiedSlotTracker::from_lives(&lives, 512);
                while let Some(mut lane) = incoming.pop() {
                    let next = tracker.next_free_slot().expect("free slot");
                    assert!(!tracker.is_occupied(next as i64, &lives));
                    lane.slot = next as i64;
                    lives.push(lane);
                    tracker.mark_occupied(next as i64);
                    crc_slot = crc_slot.wrapping_mul(0x1000_0000_01b3) ^ next as u64;
                }
                incoming.extend(lives.drain(256..));
            }
            let slot_ms = t1.elapsed().as_secs_f64() * 1e3;
            println!(
                "BENCH slot_assign_c512_admit128: {slot_ms:.3} ms (300 iters, crc=0x{crc_slot:016x})"
            );
        }

        // 3. Batch held extraction: 128 admitted keys out of 512 held entries (reversed/interleaved).
        let keys_512: Vec<crate::continuous::LaneKey> = (0..512)
            .map(|i| crate::continuous::LaneKey::new(10 + (i as u64 / 32), i % 32))
            .collect();
        let admit_128: Vec<crate::continuous::LaneKey> =
            (0..128).map(|i| keys_512[(i * 4 + 3) % 512]).collect();
        let skip_none = vec![false; admit_128.len()];
        let t2 = Instant::now();
        let mut crc_held = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..2000 {
            let mut held: VecDeque<(crate::continuous::LaneKey, u32)> = keys_512
                .iter()
                .enumerate()
                .map(|(i, &k)| (k, i as u32))
                .collect();
            let extracted =
                extract_admitted_from_deque(&mut held, &admit_128, &skip_none, |&(k, _)| Some(k));
            for slot in extracted {
                let (_, payload) = slot.expect("held");
                crc_held = crc_held.wrapping_mul(0x1000_0000_01b3) ^ u64::from(payload);
            }
            crc_held = crc_held.wrapping_mul(0x1000_0000_01b3) ^ held.len() as u64;
            if let Some((_, first_rem)) = held.front() {
                crc_held = crc_held.wrapping_mul(0x1000_0000_01b3) ^ u64::from(*first_rem);
            }
            if let Some((_, last_rem)) = held.back() {
                crc_held = crc_held.wrapping_mul(0x1000_0000_01b3) ^ u64::from(*last_rem);
            }
        }
        let held_ms = t2.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH held_extract_c512_admit128: {held_ms:.3} ms (2000 iters, crc=0x{crc_held:016x})"
        );
    }
}
