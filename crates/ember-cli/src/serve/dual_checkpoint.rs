//! Live single-pass dual-checkpoint prefill wiring for [`Serving`] (Refs #2334).
//!
//! Pairs [`crate::contract_stage::dual_checkpoint`] with live `Serving`
//! prefill staging and prefix-cache publication so eligible turns capture **two**
//! reusable checkpoints in a single prefill pass with zero extra prefill FLOPs
//! and zero duplicate KV pages:
//!
//! 1. **Aider Turn 1 (`prefix_len = 1,408`, `READ ONLY + Ok.`, editable files):**
//!    publishes both `shared_context_boundary` (before mutable editable files)
//!    and `replay_anchor` (before `<think>\n`) so mutated-file Turn 2 hits the
//!    `READ ONLY + Ok.` boundary while preserved Turn 2 hits exact `replay_anchor`.
//! 2. **Large single-system agent Turn 1 (`[system (>= 4 pages), user(task)]`):**
//!    publishes both `leading_system_boundary` (reusable by sibling sessions)
//!    and `own_session_boundary` (preserving full single-session Turn-1 -> Turn-2
//!    reuse such as `omp` conformance).
//!
//! Secondary snapshot-row reservation is strictly opportunistic (never evicts
//! cached prefixes and never causes an admission refusal; requires at least two
//! free ring rows so one row always remains available for ordinary admissions).
//! Lockstep non-DP-EP TP worlds (`self.world && !self.is_dp_ep_world()`) and
//! cold shared-head pioneers (`cold_shared_head || cold_reply_head`, which
//! publish mid-prefill to wake queued siblings) stay on the single-checkpoint
//! ladder unchanged.

use super::*;
use crate::contract_stage::dual_checkpoint::{
    dual_checkpoint_dense_ladder_cached, dual_checkpoint_mtp_prefill_ladder_cached,
    stage_dual_checkpoint_ladder_compiled_serving_deferred_with_slots, DualCheckpointSpec,
};

impl Serving {
    /// Release any unconsumed secondary snapshot-row reservation owned by a
    /// lane's in-flight dual-checkpoint plan.
    ///
    /// Safe to call unconditionally on every abandon, cancel, Narrow restage,
    /// snapshot refusal, or post-publication cleanup path.
    pub(in crate::serve) fn release_dual_checkpoint(&mut self, lane: &mut Live) {
        if let Some(spec) = lane.dual_checkpoint.take() {
            self.reserved_snapshots.remove(&spec.secondary_slot);
            self.strict_release_alias(spec.secondary_slot);
        }
    }

    /// Reserve one strictly-free ring snapshot row without evicting any cached
    /// entry, requiring at least two free ring rows before claiming one so
    /// dual-checkpointing never starves ordinary single-checkpoint admissions.
    pub(in crate::serve) fn reserve_opportunistic_secondary_snapshot_slot(
        &mut self,
        exclude_slot: i64,
    ) -> Option<i64> {
        if !self.has_snapshot_ring() || self.kv_pool.is_none() {
            return None;
        }
        let slot_lo = self.slot_lo;
        let slot_hi = self.slot_hi;
        let ring_size = (slot_hi - slot_lo + 1) as usize;
        if ring_size < 2 {
            return self.reserve_opportunistic_virtual_snapshot_slot(exclude_slot);
        }
        if !self.cached.is_empty() {
            self.resident_chain_index
                .ensure_synced(&self.cached, self.page_tokens);
        }
        let mut free_count = 0usize;
        let mut chosen: Option<i64> = None;
        let start = self.next_slot.clamp(slot_lo, slot_hi);
        let mut slot = start;
        for _ in 0..ring_size {
            let occupied = slot == exclude_slot
                || self.reserved_snapshots.contains(&slot)
                || self.cached_entry_by_slot(slot).is_some()
                || self.snapshot_alias(slot).is_some();
            if !occupied {
                free_count += 1;
                if chosen.is_none() {
                    chosen = Some(slot);
                }
                if free_count >= 2 {
                    break;
                }
            }
            slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
        }
        if free_count < 2 {
            return self.reserve_opportunistic_virtual_snapshot_slot(exclude_slot);
        }
        let selected = chosen?;
        self.reserved_snapshots.insert(selected);
        self.next_slot = if selected >= slot_hi {
            slot_lo
        } else {
            selected + 1
        };
        self.ring_alloc_clock += 1;
        Some(selected)
    }

    /// Evaluate whether `lane` qualifies for single-pass dual-checkpoint
    /// staging targeting `(lane.structural_shared_boundary, store_boundary)`
    /// and, if so, opportunistically reserve `secondary_slot`.
    pub(in crate::serve) fn try_plan_dual_checkpoint(
        &mut self,
        lane: &mut Live,
        resume: crate::contract_stage::Resume,
        store_boundary: usize,
    ) -> Option<DualCheckpointSpec> {
        // Re-staging after a restore refusal or Narrow transition must never
        // retain a stale secondary reservation from an earlier plan.
        self.release_dual_checkpoint(lane);
        if !self.session_cache
            || !self.prefix_cache
            || self.kv_pool.is_none()
            || !self.can_keep_cut_checkpoint()
            || lane.cache_bypass()
            || lane.hit_refused
            || !lane.images.is_empty()
            || lane.had_images
            || lane.cold_shared_head
            || lane.cold_reply_head
            || (self.world && !self.is_dp_ep_world())
            || !self.snapshot_row_storable(resume.snapshot_slot)
        {
            return None;
        }
        // Only chain-mode hits (`prefix_slot != snapshot_slot`) or fresh misses
        // (`prefix_len == 0`) may publish two independent checkpoint rows.
        if resume.prefix_len > 0 && resume.prefix_slot == resume.snapshot_slot {
            return None;
        }
        let min_structural = STRUCTURAL_SHARED_MIN_PAGES.saturating_mul(self.page_tokens.max(1));
        let primary_boundary = lane.structural_shared_boundary;
        // Require at least `STRUCTURAL_SHARED_MIN_PAGES` *new* uncached tokens
        // above `resume.prefix_len` before splitting a prefill ladder into an
        // extra single-lane non-completing encoder rung + snapshot. Without the
        // incremental delta check, a Turn-1 prompt hitting a resident 1,280-tok
        // preamble with `structural_shared_boundary = 1,408` (+1 page / 128 tok)
        // pays a full extra DP4-EP4 prefill launch + hetero step for negligible
        // reuse.
        if primary_boundary.saturating_sub(resume.prefix_len) < min_structural
            || primary_boundary >= store_boundary
            || store_boundary > lane.ids.len()
        {
            return None;
        }
        let secondary_slot =
            self.reserve_opportunistic_secondary_snapshot_slot(resume.snapshot_slot)?;
        let spec = DualCheckpointSpec {
            prefix_len: resume.prefix_len,
            primary_boundary,
            primary_slot: resume.snapshot_slot,
            secondary_boundary: store_boundary,
            secondary_slot,
        };
        if spec
            .validate(
                lane.ids.len(),
                lane.state_slot,
                (resume.prefix_len > 0).then_some(resume.prefix_slot),
            )
            .is_err()
        {
            self.reserved_snapshots.remove(&secondary_slot);
            self.strict_release_alias(secondary_slot);
            return None;
        }
        lane.dual_checkpoint = Some(spec);
        Some(spec)
    }

    /// Attempt to stage an MTP dual-checkpoint prefill ladder for `live`.
    ///
    /// Returns `Ok(None)` (with no leaked snapshot reservation) whenever the
    /// lane does not qualify, no spare ring row is free, or the package does
    /// not declare the required dual-checkpoint graphs, allowing the caller to
    /// fall back seamlessly to [`Self::stage_mtp_lane`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn try_stage_dual_checkpoint_mtp_lane(
        &mut self,
        live: &mut Live,
        resume: crate::contract_stage::Resume,
        execution_rows: u64,
        host_stop: bool,
        store_boundary: usize,
        cohort: usize,
    ) -> Result<Option<MtpPrefillState>> {
        let Some(spec) = self.try_plan_dual_checkpoint(live, resume, store_boundary) else {
            return Ok(None);
        };
        if let Some(s) = self.s.session.as_ref() {
            if let Err(err) =
                crate::session::page_table_row_target(s, live.slot.max(0) as usize, &live.pages)
            {
                self.release_dual_checkpoint(live);
                return Err(err);
            }
        }
        let mut staged_resume = resume;
        let (virtual_transfers, physical_slots) =
            match self.stage_dual_checkpoint_overflow_transfers(&mut staged_resume, spec) {
                Ok(res) => res,
                Err(err) => {
                    self.release_dual_checkpoint(live);
                    return Err(err);
                }
            };
        let backed_pages = self.backed_pages();
        let budget = live.budget.max(1);
        let ladder_res = {
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            cache.ensure_ready(contracts, plan);
            dual_checkpoint_mtp_prefill_ladder_cached(cache, contracts, live.ids.len(), spec)
        };
        let Ok(ladder) = ladder_res else {
            self.release_dual_checkpoint(live);
            return Ok(None);
        };
        let elide_neutral_hist = !self.deterministic;
        let staged_res = {
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            stage_dual_checkpoint_ladder_compiled_serving_deferred_with_slots(
                cache,
                contracts,
                plan,
                &ladder,
                &live.ids,
                Some(staged_resume),
                budget,
                &live.sampling,
                crate::contract_stage::Placement {
                    slot: live.slot,
                    state_slot: live.state_slot,
                    execution_rows: execution_rows.max(1),
                    page_base: resume.page_base,
                    pages: &live.pages,
                    backed_pages,
                    feature_slot: -1,
                    audio_feature_slot: -1,
                    eos_count: (live.eos.ignore_eos || live.eos.min_tokens > 0).then_some(0),
                },
                spec,
                1,
                physical_slots,
                elide_neutral_hist,
            )
        };
        let staged = match staged_res {
            Ok(staged) => staged,
            Err(_) => {
                self.release_dual_checkpoint(live);
                return Ok(None);
            }
        };
        let mut state = match self.finalize_mtp_prefill_state(
            staged.frame,
            staged.local_launches,
            staged.reports,
            false,
            live.ids.len(),
            budget,
            resume,
            live.pages.len(),
            live.slot,
            live.state_slot,
            execution_rows,
            live.eos,
            host_stop,
            cohort,
        ) {
            Ok(state) => state,
            Err(err) => {
                self.release_dual_checkpoint(live);
                return Err(err);
            }
        };
        state.virtual_transfers = virtual_transfers;
        self.metrics.mtp_prefill_ladders += 1;
        if crate::contract_stage::mtp_ladder_closes_after_snapshot_cached(
            self.dense_resident.contract_cache(),
            &self.contracts,
            &ladder.names,
        ) {
            self.metrics.mtp_prefill_closing_rungs += 1;
        }
        Ok(Some(state))
    }

    /// Attempt to stage a dense batch dual-checkpoint prefill ladder (0 decode
    /// launches, matching `batch_prefill_ladder`) for `live`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn try_stage_dual_checkpoint_dense_lane(
        &mut self,
        live: &mut Live,
        resume: crate::contract_stage::Resume,
        budget: u32,
        allow_checkpoint: bool,
    ) -> Result<
        Option<(
            ember_core::Frame,
            crate::contract_stage::DeferredLocalLaunches,
            Vec<crate::contract_stage::Report>,
            bool,
            crate::serve::snapshot_overflow::VirtualTransferPlan,
        )>,
    > {
        if !allow_checkpoint || live.cache_bypass() || !live.images.is_empty() {
            self.release_dual_checkpoint(live);
            return Ok(None);
        }
        let store_boundary = self.mtp_store_boundary(
            live.ids.len(),
            live.session_boundary,
            resume.prefix_len,
            self.prefix_exact_for_budget(
                live.exact_end_ok,
                budget,
                live.cold_reply_head || live.cold_shared_head,
            ),
        );
        let Some(spec) = self.try_plan_dual_checkpoint(live, resume, store_boundary) else {
            return Ok(None);
        };
        let mut staged_resume = resume;
        let (virtual_transfers, physical_slots) =
            match self.stage_dual_checkpoint_overflow_transfers(&mut staged_resume, spec) {
                Ok(res) => res,
                Err(err) => {
                    self.release_dual_checkpoint(live);
                    return Err(err);
                }
            };
        let backed_pages = self.backed_pages();
        let placement = crate::contract_stage::Placement {
            slot: live.slot,
            state_slot: live.state_slot,
            execution_rows: 1,
            page_base: live.resume.page_base,
            pages: &live.pages,
            backed_pages,
            feature_slot: -1,
            audio_feature_slot: -1,
            eos_count: None,
        };
        let (ladder, sentinel_staged) = {
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            cache.ensure_ready(contracts, plan);
            let sentinel = cache.pending_token_capacity().is_some();
            // `budget = 1` emits 0 decode launches (prefill + both snapshots only),
            // matching `batch_prefill_ladder`.
            let Ok(ladder) = dual_checkpoint_dense_ladder_cached(cache, live.ids.len(), 1, spec)
            else {
                self.release_dual_checkpoint(live);
                return Ok(None);
            };
            (ladder, sentinel)
        };
        let elide_neutral_hist = !self.deterministic;
        let staged_res = {
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            stage_dual_checkpoint_ladder_compiled_serving_deferred_with_slots(
                cache,
                contracts,
                plan,
                &ladder,
                &live.ids,
                Some(staged_resume),
                budget,
                &live.sampling,
                placement,
                spec,
                1,
                physical_slots,
                elide_neutral_hist,
            )
        };
        let staged = match staged_res {
            Ok(staged) => staged,
            Err(_) => {
                self.release_dual_checkpoint(live);
                return Ok(None);
            }
        };
        if !staged.reports.iter().any(|report| report.sample) {
            self.release_dual_checkpoint(live);
            return Ok(None);
        }
        Ok(Some((
            staged.frame,
            staged.local_launches,
            staged.reports,
            sentinel_staged,
            virtual_transfers,
        )))
    }

    /// Early post-prefill publication for a lane carrying a completed
    /// dual-checkpoint plan (`primary_slot` at `primary_boundary`, then
    /// `secondary_slot` at `secondary_boundary` as a zero-duplicate-page chain
    /// child of `primary_slot`).
    ///
    /// Returns `Some(published)` if this method handled the lane's early
    /// publication (or intentionally deferred it), or `None` if `lane` has no
    /// active `dual_checkpoint` and the caller should run the standard
    /// single-checkpoint early publication path.
    pub(in crate::serve) fn publish_dual_checkpoint_early(
        &mut self,
        lane: &mut Live,
    ) -> Option<bool> {
        let spec = lane.dual_checkpoint?;
        let prefill_active = lane.prefill.is_some() || lane.mtp_prefill.is_some();
        if lane.cache_bypass()
            || lane.sharded_kv_active
            || lane.had_images
            || lane.early_prefix_attempted
            || lane.done
            || lane.gone
            || lane.failure.is_some()
            || lane.completion.is_some()
            || lane.holds_world_fact()
            || lane.host_return_pending()
            || prefill_active
            || lane.hit_refused
            || lane.restore_refused()
            || lane.pool_lease.is_none()
            || !self.snapshot_row_storable(spec.primary_slot)
            || !self.snapshot_row_storable(spec.secondary_slot)
            || (lane.resume.prefix_len > 0
                && self
                    .cached_entry_by_slot_matching(lane.resume.prefix_slot, |entry| {
                        !entry.poisoned && entry.in_chain()
                    })
                    .is_none())
        {
            return Some(false);
        }
        let effective_boundary = lane
            .cache_boundary
            .max(lane.mtp_prefill.as_ref().map_or(0, |st| st.cache_boundary));
        // If either snapshot was refused (`effective_boundary < secondary_boundary`),
        // release the secondary slot fail-closed and fall through to standard
        // single-checkpoint handling. Never let `lane.cache_boundary` exceed
        // `spec.primary_boundary`, which is the only span written to
        // `lane.resume.snapshot_slot` (`spec.primary_slot`).
        if effective_boundary < spec.secondary_boundary {
            let clamped = if effective_boundary >= spec.primary_boundary {
                spec.primary_boundary
            } else {
                0
            };
            lane.cache_boundary = clamped;
            if let Some(st) = lane.mtp_prefill.as_mut() {
                st.cache_boundary = clamped;
            }
            self.release_dual_checkpoint(lane);
            return None;
        }
        let page_tokens = self.page_tokens.max(1);
        let state_arm = if lane.mtp_prefill.is_some() {
            StateArm::Speculative
        } else {
            lane_state_arm(lane)
        };
        let dense_structural = lane.prefill_cohort > 1 && state_arm == StateArm::Dense;
        let Some(boot) = self.prefix_boot.as_ref() else {
            return Some(false);
        };
        // Mirror `publish_early_prefill_prefix`: when `prefix_len == 0` and an
        // existing resident entry already covers a strict prefix OR an exact
        // equal span of `primary_boundary`, defer publication until decode ends
        // (`publish_dual_checkpoint_final`) so:
        // 1. `lane.pool_lease` pages actively read by GPU decode are not dropped
        //    by chaining, and
        // 2. `spec.secondary_slot` (`Consumed == secondary_boundary`) stays
        //    reserved and is salvaged at decode end chained under the existing
        //    `primary_boundary` entry instead of dropping `secondary_slot` or
        //    publishing `primary_slot` under `secondary_boundary`.
        if lane.resume.prefix_len == 0 && spec.primary_boundary >= page_tokens {
            let Some(key) = store_key_with_salt_shared(
                boot,
                &lane.ids,
                lane.reasoning_expected,
                &self.render,
                spec.primary_boundary,
                lane.cache_salt,
            ) else {
                return Some(false);
            };
            let chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                &self.prompt_tokens,
                key.prefix.tokens.as_slice(),
                page_tokens,
                key.domain_digest(),
            );
            if self
                .resident_chain_index
                .find_chain_parent_slot(
                    &self.cached,
                    page_tokens,
                    &key,
                    &lane.ids[..spec.primary_boundary],
                    state_arm,
                    Some(chain.as_ref()),
                )
                .is_some()
                || self
                    .resident_chain_index
                    .find_redundant_store_index(
                        &self.cached,
                        page_tokens,
                        &key,
                        &lane.ids[..spec.primary_boundary],
                        state_arm,
                        Some(chain.as_ref()),
                    )
                    .is_some()
            {
                // Avoid re-hashing on every decode step; `publish_dual_checkpoint_final`
                // settles `lane.dual_checkpoint.take()` when decode finishes.
                lane.early_prefix_attempted = true;
                return Some(false);
            }
        }
        lane.early_prefix_attempted = true;
        let _ = lane.dual_checkpoint.take();
        let published =
            self.commit_dual_checkpoint_entries(lane, spec, state_arm, dense_structural, true);
        Some(published)
    }

    /// Final (decode-end) publication for a lane whose `dual_checkpoint` was
    /// deferred past early publication (or ran without early publication).
    ///
    /// Returns `true` if `lane` carried an active `dual_checkpoint` that this
    /// method settled (published or cleaned up), or `false` if the caller
    /// should run the standard single-checkpoint [`Self::publish_lane_prefix`].
    pub(in crate::serve) fn publish_dual_checkpoint_final(&mut self, lane: &mut Live) -> bool {
        let Some(spec) = lane.dual_checkpoint.take() else {
            return false;
        };
        if lane.cache_bypass()
            || lane.sharded_kv_active
            || lane.had_images
            || lane.hit_refused
            || lane.cache_boundary < spec.secondary_boundary
        {
            self.reserved_snapshots.remove(&spec.secondary_slot);
            self.strict_release_alias(spec.secondary_slot);
            // `lane.resume.snapshot_slot` is `spec.primary_slot` (whose GPU row
            // only ever holds `spec.primary_boundary`). Never fall through to
            // single-checkpoint `publish_lane_prefix` with any span other than
            // `spec.primary_boundary`, or when `hit_refused` aborts dual publication.
            if lane.hit_refused || lane.cache_boundary != spec.primary_boundary {
                lane.cache_boundary = 0;
            }
            return false;
        }
        let state_arm = lane_state_arm(lane);
        let dense_structural = lane.prefill_cohort > 1 && state_arm == StateArm::Dense;
        let _ = self.commit_dual_checkpoint_entries(lane, spec, state_arm, dense_structural, false);
        true
    }

    /// Commit `spec.primary_slot` (`primary_boundary`) followed by
    /// `spec.secondary_slot` (`secondary_boundary`) as a zero-duplicate-page
    /// chain child of `spec.primary_slot`.
    fn commit_dual_checkpoint_entries(
        &mut self,
        lane: &mut Live,
        spec: DualCheckpointSpec,
        state_arm: StateArm,
        dense_structural: bool,
        pin_for_decode: bool,
    ) -> bool {
        let cache_owner = lane.per_request.cache_owner;
        if cache_owner != 0 {
            self.cache_events.set_owner(cache_owner);
        }
        self.cache_events.last_store_suppressed = None;
        let store_started = (lane.resume.prefix_len == 0 && self.cache_events.enabled())
            .then(std::time::Instant::now);

        let primary_ok = if lane.resume.prefix_len == 0 {
            let stored = self.prefix_store_with_dense_and_salt_shared(
                &lane.ids,
                spec.primary_boundary,
                spec.primary_boundary,
                lane.reasoning_expected,
                spec.primary_slot,
                lane.resume.page_base,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.pages.len(),
                state_arm,
                &[],
                false,
                dense_structural,
                lane.cache_salt,
            );
            if stored {
                self.prefix_finish_miss(lane.prefix_ticket.take(), true, spec.primary_slot);
            }
            stored
        } else {
            self.prefix_finish_hit_session_with_dense_and_salt_shared(
                lane.prefix_ticket.take(),
                lane.resume.prefix_len,
                lane.resume.prefix_slot,
                spec.primary_slot,
                &lane.ids,
                spec.primary_boundary,
                spec.primary_boundary,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.reasoning_expected,
                false,
                state_arm,
                dense_structural,
                lane.cache_salt,
            )
        };

        if !primary_ok {
            let primary_reason = self
                .cache_events
                .last_store_suppressed
                .take()
                .map(|(reason, _)| reason);
            // Decode-end cold miss whose `primary_boundary` was suppressed
            // (typically `"equal_span"` in a concurrent cold wave where a
            // sibling already published `primary_boundary`): release duplicate
            // `spec.primary_slot` and salvage genuine `spec.secondary_slot`
            // (`Consumed == spec.secondary_boundary`), which chains cleanly
            // under the existing `primary_boundary` entry with zero duplicate
            // KV pages.
            if !pin_for_decode && lane.resume.prefix_len == 0 {
                self.reserved_snapshots.remove(&spec.primary_slot);
                self.strict_release_alias(spec.primary_slot);
                self.cache_events.last_store_suppressed = None;
                let secondary_only_ok = self.prefix_store_with_dense_and_salt_shared(
                    &lane.ids,
                    spec.secondary_boundary,
                    spec.secondary_boundary,
                    lane.reasoning_expected,
                    spec.secondary_slot,
                    lane.resume.page_base,
                    &lane.pages,
                    lane.pool_lease.as_mut(),
                    lane.pages.len(),
                    state_arm,
                    &[],
                    false,
                    dense_structural,
                    lane.cache_salt,
                );
                // `spec.primary_slot` was already removed from `reserved_snapshots`
                // and alias-released above; pass `spec.secondary_slot` so
                // `prefix_finish_miss` closes the ticket, clears its reservation,
                // and releases its strict alias unconditionally.
                self.prefix_finish_miss(
                    lane.prefix_ticket.take(),
                    secondary_only_ok,
                    spec.secondary_slot,
                );
                if secondary_only_ok {
                    lane.cache_boundary = spec.secondary_boundary;
                    self.note_session_slot(
                        lane.session.as_deref(),
                        lane.cache_salt,
                        spec.secondary_slot,
                    );
                    self.stamp_snapshot_writer(
                        spec.secondary_slot,
                        lane.slot,
                        lane.resume.generation,
                    );
                    self.note_trailing_anchor_committed(
                        spec.secondary_slot,
                        &lane.ids,
                        lane.probed_trailing_anchor.take(),
                        lane.suppressed_trailing_anchor.take(),
                    );
                } else {
                    lane.cache_boundary = 0;
                }
                if let Some(started) = store_started {
                    let (slot, span, origin, reason) = if secondary_only_ok {
                        let (span, origin) = self
                            .cached
                            .iter()
                            .find(|entry| entry.slot == spec.secondary_slot)
                            .map_or((spec.secondary_boundary, None), |entry| {
                                (entry.key.span(), entry.host_origin)
                            });
                        (spec.secondary_slot, span, origin, None)
                    } else {
                        let fallback_reason = self
                            .cache_events
                            .last_store_suppressed
                            .take()
                            .map(|(reason, _)| reason)
                            .or(primary_reason);
                        (
                            spec.primary_slot,
                            spec.primary_boundary,
                            None,
                            fallback_reason,
                        )
                    };
                    self.cache_record_store(
                        cache_owner,
                        secondary_only_ok,
                        reason,
                        slot,
                        span,
                        origin,
                        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
                if cache_owner != 0 {
                    self.cache_events.end_owner(cache_owner);
                }
                return secondary_only_ok;
            }

            if let Some(started) = store_started {
                self.cache_record_store(
                    cache_owner,
                    false,
                    primary_reason,
                    spec.primary_slot,
                    spec.primary_boundary,
                    None,
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
            }
            self.reserved_snapshots.remove(&spec.secondary_slot);
            self.strict_release_alias(spec.secondary_slot);
            if lane.resume.prefix_len == 0 {
                // Early cold-miss suppression (`pin_for_decode == true`) keeps
                // `spec.primary_slot` (`lane.resume.snapshot_slot`) and
                // `lane.prefix_ticket` reserved until decode-end
                // `publish_lane_prefix`. Clamp `lane.cache_boundary` down to
                // `spec.primary_boundary` (the exact span GPU `snapshot1 #1`
                // wrote to `spec.primary_slot`) so decode-end
                // `publish_lane_prefix` can NEVER publish `spec.primary_slot`
                // under `spec.secondary_boundary` (`restore1 status 3, error 72`).
                lane.cache_boundary = spec.primary_boundary;
            } else {
                // `prefix_finish_hit_session_with_dense_and_salt` already
                // closed `lane.prefix_ticket` and released `spec.primary_slot`;
                // zero `cache_boundary` so decode-end `publish_lane_prefix`
                // cannot retry into an unreserved row even if `prefix_slot`
                // cannot be re-pinned below.
                lane.cache_boundary = 0;
                if pin_for_decode {
                    if self
                        .cached
                        .mutate_metadata_by_slot_ret(
                            lane.resume.prefix_slot,
                            &mut self.resident_chain_index,
                            CachedPrefix::claim_reader,
                        )
                        .is_some()
                    {
                        lane.early_prefix_slot = Some(lane.resume.prefix_slot);
                    } else {
                        // `prefix_finish_hit_session_with_dense_and_salt` already
                        // closed the ticket, unpinned `prefix_slot`, and freed
                        // `spec.primary_slot`. Detach both row ids so decode-end
                        // `publish_lane_prefix`/`abandon_lane_prefix` cannot
                        // double-release another lane's newly reserved row.
                        lane.resume.prefix_slot = -1;
                        lane.resume.snapshot_slot = -1;
                    }
                }
            }
            if cache_owner != 0 {
                self.cache_events.end_owner(cache_owner);
            }
            return false;
        }

        if let Some(started) = store_started {
            let (span, origin) = self
                .cached
                .iter()
                .find(|entry| entry.slot == spec.primary_slot)
                .map_or((spec.primary_boundary, None), |entry| {
                    (entry.key.span(), entry.host_origin)
                });
            self.cache_record_store(
                cache_owner,
                true,
                None,
                spec.primary_slot,
                span,
                origin,
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }

        self.note_session_slot(lane.session.as_deref(), lane.cache_salt, spec.primary_slot);
        self.stamp_snapshot_writer(spec.primary_slot, lane.slot, lane.resume.generation);
        // Pin `primary_slot` while extending it into `secondary_slot`;
        // `prefix_finish_hit_session_with_dense_and_salt` releases that pin
        // and clears `spec.secondary_slot` from `self.reserved_snapshots`.
        self.cached.mutate_metadata_by_slot(
            spec.primary_slot,
            &mut self.resident_chain_index,
            CachedPrefix::claim_reader,
        );
        let secondary_ok = self.prefix_finish_hit_session_with_dense_and_salt_shared(
            None,
            spec.primary_boundary,
            spec.primary_slot,
            spec.secondary_slot,
            &lane.ids,
            spec.secondary_boundary,
            spec.secondary_boundary,
            &lane.pages,
            lane.pool_lease.as_mut(),
            lane.reasoning_expected,
            false,
            state_arm,
            dense_structural,
            lane.cache_salt,
        );
        if secondary_ok {
            lane.cache_boundary = spec.secondary_boundary;
            self.note_session_slot(
                lane.session.as_deref(),
                lane.cache_salt,
                spec.secondary_slot,
            );
            self.stamp_snapshot_writer(spec.secondary_slot, lane.slot, lane.resume.generation);
            self.note_trailing_anchor_committed(
                spec.secondary_slot,
                &lane.ids,
                lane.probed_trailing_anchor.take(),
                lane.suppressed_trailing_anchor.take(),
            );
            if pin_for_decode {
                if let Some((tag, pages)) = self.cached.mutate_metadata_by_slot_ret(
                    spec.secondary_slot,
                    &mut self.resident_chain_index,
                    |entry| {
                        entry.claim_reader();
                        (
                            entry.lease.as_ref().map_or(0, PageLease::tag),
                            entry.pages.len(),
                        )
                    },
                ) {
                    lane.prefix_tag = tag;
                    lane.published_prefix_pages = pages;
                    lane.early_prefix_slot = Some(spec.secondary_slot);
                } else {
                    lane.cache_boundary = 0;
                    lane.resume.prefix_slot = -1;
                    lane.resume.snapshot_slot = -1;
                }
            }
        } else {
            lane.cache_boundary = spec.primary_boundary;
            if pin_for_decode {
                if let Some((tag, pages)) = self.cached.mutate_metadata_by_slot_ret(
                    spec.primary_slot,
                    &mut self.resident_chain_index,
                    |entry| {
                        entry.claim_reader();
                        (
                            entry.lease.as_ref().map_or(0, PageLease::tag),
                            entry.pages.len(),
                        )
                    },
                ) {
                    lane.prefix_tag = tag;
                    lane.published_prefix_pages = pages;
                    lane.early_prefix_slot = Some(spec.primary_slot);
                } else {
                    lane.cache_boundary = 0;
                    lane.resume.prefix_slot = -1;
                    lane.resume.snapshot_slot = -1;
                }
            }
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract_stage::{kind, terminal_39dbfb93_contract};
    use crate::serve::tests::{declare_restore_graph, pair, test_live};
    use ember_core::contract::ContractInput;
    use ember_core::stage_contract::indexing;

    fn admit_test(serving: &mut Serving, ids: &[u32], budget: u32) -> PrefixAdmission {
        serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                ids,
                budget,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("prefix_admit succeeds")
    }

    fn live_dual_checkpoint_serving(ring_rows: i64, pool_pages: usize) -> Serving {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.kv_pool = Some(PagePool::new(pool_pages));
        serving.page_tokens = 128;
        serving.contracts.model = terminal_39dbfb93_contract();
        serving.contracts.model.cache.page_tokens = 128;
        serving.contracts.serving_page_tokens = 128;
        serving.contracts.max_sequence_tokens = 32_768;
        serving.contract = true;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving.max_batch = 4;
        serving.slot_lo = 1;
        serving.slot_hi = ring_rows;
        serving.snapshot_row_lo = 1;
        serving.next_slot = 1;
        serving.state_block_rows = 1;
        serving.prefix_boot = Some(crate::serve::tests::test_boot(0x44, 128));
        serving.mtp_catalog = Some(
            crate::serve::sim4::SimWideSpec::rehearsal()
                .catalogue
                .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits),
        );
        declare_restore_graph(&mut serving);
        if !serving
            .contracts
            .model
            .graphs
            .iter()
            .any(|g| g.kind == kind::RESUME)
        {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: "resume1".to_string(),
                    kind: kind::RESUME,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
        for graph in &mut serving.contracts.model.graphs {
            if graph.kind == kind::SNAPSHOT {
                graph.inputs = vec![
                    ContractInput {
                        name: "snapshot_state_row".into(),
                        source: 18,
                        indexing: indexing::SUBMISSION_ROW,
                        value_offset: 0,
                        padding: 0,
                        tensor: None,
                    },
                    ContractInput {
                        name: "snapshot_consumed_tokens".into(),
                        source: 20,
                        indexing: indexing::SUBMISSION_ROW,
                        value_offset: 0,
                        padding: 0,
                        tensor: None,
                    },
                ];
            }
        }
        let buf = |name: &str, len: u64, offset: u64| BufferBinding {
            name: name.into(),
            capacity: len * 8,
            dtype: "int64".into(),
            shape: vec![len],
            device: Some("device-0".into()),
            offset: Some(offset),
            arena_selector: None,
        };
        serving.plan_override = Some(ember_core::plan::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "device-0".into(),
                va: 0x1000_0000,
                size: 1 << 24,
                declared: 1 << 24,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 32,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buf("token_ids", 32_768, 0),
                buf("snapshot_state_row", 1, 0x4_0000),
                buf("snapshot_consumed_tokens", 1, 0x4_1000),
                buf("request_pending_token", 32, 0x4_2000),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        });
        serving
    }

    fn admit_live_lane(
        serving: &mut Serving,
        ids: Vec<u32>,
        structural_shared_boundary: usize,
        own_boundary: usize,
        replay_anchor: usize,
        budget: u32,
    ) -> Live {
        let admission = admit_test(serving, &ids, budget);
        let prefix_len = admission.resume.prefix_len;
        let matched_slot = (prefix_len > 0).then_some(admission.resume.prefix_slot);
        let plan = serving.resolve_admission_checkpoint(
            &ids,
            budget,
            own_boundary,
            own_boundary,
            replay_anchor,
            false,
            false,
            matched_slot,
            prefix_len,
            false,
        );
        let page = serving.page_tokens;
        let total_pages = page_count_for(page, ids.len(), budget);
        let mut lane = test_live(pair().0);
        lane.ids = Arc::new(ids);
        lane.budget = budget;
        lane.slot = 0;
        lane.state_slot = 0;
        lane.resume = admission.resume;
        lane.cache_boundary = prefix_len;
        lane.session_boundary = plan.session_boundary;
        lane.own_session_boundary = plan.own_session_boundary;
        lane.replay_anchor = plan.replay_anchor;
        lane.structural_shared_boundary = structural_shared_boundary;
        lane.probed_trailing_anchor = plan.probed_trailing_anchor;
        lane.suppressed_trailing_anchor = plan.suppressed_trailing_anchor;
        lane.exact_end_ok = plan.exact_end_ok;
        lane.cold_reply_head = plan.cold_reply_head;
        lane.cold_shared_head = plan.cold_shared_head;
        lane.prefix_ticket = admission.ticket;
        lane.prefix_view = admission.view;

        let prefix_pages = prefix_len / page;
        let suffix_pages = total_pages.saturating_sub(prefix_pages);
        let lease = serving
            .kv_pool
            .as_ref()
            .expect("pooled")
            .lease(suffix_pages)
            .expect("lease suffix pages");
        let mut pages: Vec<i32> = if prefix_len > 0 {
            serving
                .cached
                .iter()
                .find(|entry| entry.slot == admission.resume.prefix_slot)
                .expect("restored prefix entry")
                .pages
                .clone()
        } else {
            Vec::new()
        };
        pages.extend(lease.pages().iter().map(|&p| p as i32));
        lane.pages = pages;
        lane.pool_lease = Some(lease);
        lane
    }

    /// End-to-end live `Serving` MTP dual-checkpoint test reproducing Aider:
    /// 1) Primer (`1,425` tok) seeds whole-page `1,408` preamble (`#2358` invariant).
    /// 2) Exercise A Turn 1 (`[1,408 preamble, READ ONLY + Ok. (2,048), editable files, <think>]`
    ///    = `2,534` tok) stages ONE MTP prefill ladder with TWO snapshots (`2,048` and `2,533`)
    ///    into distinct ring rows and publishes BOTH via `publish_early_prefill_prefix` with
    ///    zero duplicate KV pages and zero leaked reservations.
    /// 3) Exercise A Turn 2 with MUTATED editable files hits `2,048` (not `1,408`)!
    /// 4) Exercise A Turn 2 with PRESERVED editable files & stripped `<think>` hits `2,533`!
    /// 5) Distinct Exercise B still hits the intact `1,408` primer root!
    #[test]
    fn live_mtp_dual_checkpoint_aider_hits_read_only_on_mutated_turn2_and_replay_anchor_on_preserved(
    ) {
        let mut serving = live_dual_checkpoint_serving(16, 128);
        let page = serving.page_tokens;
        let preamble: Vec<u32> = (10_000..11_408).collect(); // 1,408 tok = 11 pages

        // 1. Cold primer (1,425 tok): single-checkpoint whole-page `1,408`.
        let mut primer = preamble.clone();
        primer.extend(20_000..20_016);
        primer.push(99_001);
        let mut primer_lane = admit_live_lane(&mut serving, primer, 1_408, 1_408, 1_424, 16);
        let primer_resume = primer_lane.resume;
        serving
            .prepare_mtp_lane(&mut primer_lane, primer_resume, 1)
            .expect("primer prepare_mtp_lane");
        assert!(
            primer_lane.dual_checkpoint.is_none(),
            "primer with structural_shared == store_boundary must stay single-checkpoint"
        );
        let primer_st = primer_lane.mtp_prefill.take().expect("mtp_prefill");
        assert_eq!(
            primer_st
                .reports
                .iter()
                .filter(|r| r.boundary.is_some())
                .count(),
            1
        );
        primer_lane.cache_boundary = 1_408;
        assert!(serving.publish_early_prefill_prefix(&mut primer_lane));
        serving.publish_lane_prefix(&mut primer_lane);
        drop(primer_lane);
        assert!(serving.reserved_snapshots.is_empty());

        // 2. Exercise A Turn 1: hits `1,408`, has `READ ONLY + Ok.` at `2,048` (16 pages),
        //    and `replay_anchor` at `2,533` (`prompt_len = 2,534`).
        let mut ex_a = preamble.clone();
        ex_a.extend(30_000..30_640); // READ ONLY + Ok. -> 2,048 tok (16 pages)
        ex_a.extend(40_000..40_485); // editable files -> 2,533 tok
        ex_a.push(99_001); // <think>\n -> 2,534 tok
        let mut lane_a = admit_live_lane(&mut serving, ex_a.clone(), 2_048, 2_432, 2_533, 64);
        assert_eq!(lane_a.resume.prefix_len, 1_408);
        let resume_a = lane_a.resume;
        serving
            .prepare_mtp_lane(&mut lane_a, resume_a, 1)
            .expect("dual-checkpoint prepare_mtp_lane");
        let spec = lane_a
            .dual_checkpoint
            .expect("Exercise A Turn 1 must activate dual-checkpoint");
        assert_eq!(spec.prefix_len, 1_408);
        assert_eq!(spec.primary_boundary, 2_048);
        assert_eq!(spec.secondary_boundary, 2_533);
        assert_ne!(spec.primary_slot, spec.secondary_slot);
        assert!(serving.reserved_snapshots.contains(&spec.primary_slot));
        assert!(serving.reserved_snapshots.contains(&spec.secondary_slot));

        // Verify staged MTP ladder has both snapshots at 2,048 and 2,533.
        let st_a = lane_a.mtp_prefill.take().expect("staged dual mtp_prefill");
        let snap_bounds: Vec<usize> = st_a.reports.iter().filter_map(|r| r.boundary).collect();
        assert_eq!(snap_bounds, vec![2_048, 2_533]);
        lane_a.cache_boundary = 2_533;
        assert!(serving.publish_early_prefill_prefix(&mut lane_a));
        assert!(lane_a.dual_checkpoint.is_none());
        assert_eq!(lane_a.early_prefix_slot, Some(spec.secondary_slot));
        assert!(
            serving.reserved_snapshots.is_empty(),
            "both snapshot reservations must be closed after early dual publish"
        );

        // Verify zero duplicate KV pages across the 3-node chain (`1,408 -> 2,048 -> 2,533`):
        // 1,408 = 11 pages, 2,048 = +5 pages, 2,533 = +3 whole pages = 19 resident pages total!
        let resident_pages: usize = serving
            .cached
            .iter()
            .map(|e| e.lease.as_ref().map_or(0, PageLease::len))
            .sum();
        assert_eq!(
            resident_pages,
            2_533 / page,
            "3-node chain must hold exact floor(2533/128)=19 unique pages with zero duplicates"
        );

        // Release lane A decode pin.
        serving.publish_lane_prefix(&mut lane_a);
        drop(lane_a);

        // 3. Exercise A Turn 2 with MUTATED editable files (diverges right after 2,048):
        //    must hit `2,048` instead of falling back to `1,408`!
        let mut ex_a_t2_mut = ex_a[..2_048].to_vec();
        ex_a_t2_mut.extend(50_000..50_700);
        ex_a_t2_mut.push(99_001);
        let adm_mut = admit_test(&mut serving, &ex_a_t2_mut, 64);
        assert_eq!(
            adm_mut.resume.prefix_len, 2_048,
            "mutated-file Turn 2 must hit READ ONLY + Ok. checkpoint 2,048"
        );
        serving.prefix_abandon(
            adm_mut.ticket,
            adm_mut.resume.prefix_slot,
            adm_mut.resume.snapshot_slot,
        );

        // 4. Exercise A Turn 2 with PRESERVED editable files & stripped `<think>`:
        //    must hit exact unaligned `2,533`!
        let mut ex_a_t2_pres = ex_a[..2_533].to_vec();
        ex_a_t2_pres.extend(60_000..60_300);
        ex_a_t2_pres.push(99_001);
        let adm_pres = admit_test(&mut serving, &ex_a_t2_pres, 64);
        assert_eq!(
            adm_pres.resume.prefix_len, 2_533,
            "preserved Turn 2 must hit exact replay_anchor 2,533"
        );
        serving.prefix_abandon(
            adm_pres.ticket,
            adm_pres.resume.prefix_slot,
            adm_pres.resume.snapshot_slot,
        );

        // 5. Distinct Exercise B still hits the intact `1,408` root preamble!
        let mut ex_b = preamble.clone();
        ex_b.extend(70_000..70_900);
        let adm_b = admit_test(&mut serving, &ex_b, 64);
        assert_eq!(adm_b.resume.prefix_len, 1_408);
        serving.prefix_abandon(
            adm_b.ticket,
            adm_b.resume.prefix_slot,
            adm_b.resume.snapshot_slot,
        );
        assert!(serving.reserved_snapshots.is_empty());
    }

    /// Large bare single-system Turn 1 (`[system(768 tok), user(256 tok)]`,
    /// `prefix_len == 0`) dual-checkpoints `(768, 1024)` so a sibling session
    /// hits `768` while same-session Turn 2 hits `1024` (preserving full OMP
    /// Turn-1 -> Turn-2 boundary). Also verifies dense staging, ring-exhaustion
    /// fallback, and zero-leak cleanup on `abandon_lane_prefix`.
    #[test]
    fn live_dual_checkpoint_single_system_dense_and_abandon_cleanup() {
        let mut serving = live_dual_checkpoint_serving(8, 128);
        serving.mtp = false;

        let system: Vec<u32> = (1_000..1_768).collect(); // 768 tok (6 pages >= 4)
        let mut session1 = system.clone();
        session1.extend(2_000..2_260); // prompt_len = 1,028, own_boundary = 1,024

        let mut lane1 = admit_live_lane(&mut serving, session1.clone(), 768, 1_024, 1_026, 32);
        let resume1 = lane1.resume;
        let (frame, local_launches, reports, _, _) = serving
            .try_stage_dual_checkpoint_dense_lane(&mut lane1, resume1, 32, true)
            .expect("dense dual staging succeeds")
            .expect("qualifies for dense dual checkpoint");
        assert!(!local_launches.is_empty());
        // Disjoint ownership invariant: no launch appears in both `local_launches` and `frame.writes`.
        for w in &frame.writes {
            assert!(local_launches.get(w.launch).is_none());
        }
        assert!(reports.iter().any(|r| r.sample));
        let snap_bounds: Vec<usize> = reports.iter().filter_map(|r| r.boundary).collect();
        assert_eq!(snap_bounds, vec![768, 1_024]);

        // Publish at decode end (`publish_lane_prefix`, non-early path).
        lane1.cache_boundary = 1_024;
        serving.publish_lane_prefix(&mut lane1);
        assert!(lane1.dual_checkpoint.is_none());
        assert!(serving.reserved_snapshots.is_empty());
        drop(lane1);

        // Sibling session sharing only `system` hits `768`!
        let mut sibling = system.clone();
        sibling.extend(3_000..3_200);
        let adm_sib = admit_test(&mut serving, &sibling, 32);
        assert_eq!(adm_sib.resume.prefix_len, 768);
        serving.prefix_abandon(
            adm_sib.ticket,
            adm_sib.resume.prefix_slot,
            adm_sib.resume.snapshot_slot,
        );

        // Same session Turn 2 hits full `1,024`!
        let mut turn2 = session1[..1_024].to_vec();
        turn2.extend(4_000..4_200);
        let adm_t2 = admit_test(&mut serving, &turn2, 32);
        assert_eq!(adm_t2.resume.prefix_len, 1_024);
        serving.prefix_abandon(
            adm_t2.ticket,
            adm_t2.resume.prefix_slot,
            adm_t2.resume.snapshot_slot,
        );

        // Abandoning a dual-checkpoint lane before publication must release BOTH rows cleanly.
        let mut abort_prompt: Vec<u32> = (8_000..9_028).collect();
        abort_prompt.push(99_001);
        let mut abort_lane = admit_live_lane(&mut serving, abort_prompt, 768, 1_024, 1_026, 32);
        let abort_resume = abort_lane.resume;
        assert!(serving
            .try_plan_dual_checkpoint(&mut abort_lane, abort_resume, 1_024)
            .is_some());
        assert_eq!(serving.reserved_snapshots.len(), 2);
        serving.abandon_lane_prefix(&mut abort_lane);
        assert!(abort_lane.dual_checkpoint.is_none());
        assert!(
            serving.reserved_snapshots.is_empty(),
            "abandon_lane_prefix must release both primary and secondary snapshot rows"
        );

        // Ring pressure (only 1 free row left): opportunistically declines dual-checkpoint
        // with zero eviction and zero refusal.
        let mut tight = live_dual_checkpoint_serving(2, 64);
        let p: Vec<u32> = (11_000..12_028).collect();
        let mut tight_lane = admit_live_lane(&mut tight, p, 768, 1_024, 1_026, 32);
        let tight_resume = tight_lane.resume;
        // 1 of 2 ring rows is already reserved by `tight_resume.snapshot_slot`, leaving 1 free row < 2.
        assert!(
            tight
                .try_plan_dual_checkpoint(&mut tight_lane, tight_resume, 1_024)
                .is_none(),
            "must decline dual-checkpoint when fewer than 2 free ring rows remain"
        );
        tight.abandon_lane_prefix(&mut tight_lane);
        assert!(tight.reserved_snapshots.is_empty());
    }

    /// Regression test closing `#2378 rev #9368` NOTE 1:
    /// Real HTTP JSON Aider Turn 1 (`[system, user(example), assistant(example),
    /// user(READ ONLY), assistant("Ok."), user(editable)]`, where `has_assistant == true`)
    /// MUST populate `ChatInput.structural_shared_boundary` automatically through
    /// `chat_input_with_raw` (on both cold miss and `ExactTokenized` cache hit) and
    /// activate live dual-checkpoint staging with zero hardcoded boundaries.
    #[test]
    fn aider_http_chat_input_populates_structural_shared_boundary_and_activates_live_dual_checkpoint(
    ) {
        let (serving, _) = crate::serve::agent_conformance::trace_serving_at_dsv41(128);
        let page = serving.page_tokens;
        assert_eq!(page, 128);

        let system = "You are Aider. Propose minimal, exact code edits.";
        let fewshot_user = "Example: fix an off-by-one bug in counter.rs.";
        let fewshot_asst = "I will change `<` to `<=` in counter.rs.";
        let read_only = "READ ONLY reference file crates/ember-cli/src/serve/dual_checkpoint.rs:\n\
                         fn reserve_opportunistic_secondary_snapshot_slot() -> Option<i64> { None }\n"
            .repeat(48);
        let editable = "Editable file crates/ember-cli/src/serve/chat.rs:\n\
                        // Apply the requested refactor and keep all conformance tests green.\n"
            .repeat(24);
        let req = serde_json::json!({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": fewshot_user},
                {"role": "assistant", "content": fewshot_asst},
                {"role": "user", "content": read_only},
                {"role": "assistant", "content": "Ok, I will use these files as references."},
                {"role": "user", "content": editable}
            ],
            "max_tokens": 64
        });

        let parse = |s: &Serving| match crate::serve::chat_input_with_raw(
            s,
            &s.tokenizer,
            &req,
            "/v1/chat/completions",
            None,
            true,
        )
        .expect("chat_input_with_raw succeeds")
        {
            crate::serve::raw_body_cache::ChatInputRawOutcome::Admitted(input, _) => input,
            crate::serve::raw_body_cache::ChatInputRawOutcome::Fallback => {
                unreachable!("full parse never falls back")
            }
        };

        let first = parse(&serving);
        let cached = parse(&serving);
        assert!(
            !first.shared_head,
            "assistant-containing Aider turn must not override single-checkpoint shared_head"
        );
        assert!(
            first.structural_shared_boundary >= STRUCTURAL_SHARED_MIN_PAGES * page,
            "Aider READ ONLY + Ok. turn must populate structural_shared_boundary automatically, got {}",
            first.structural_shared_boundary
        );
        assert!(
            first.structural_shared_boundary < first.own_session_boundary,
            "structural_shared_boundary ({}) must sit strictly before own_session_boundary ({})",
            first.structural_shared_boundary,
            first.own_session_boundary
        );
        assert_eq!(
            cached.structural_shared_boundary, first.structural_shared_boundary,
            "ExactTokenized cache hit must preserve structural_shared_boundary"
        );

        // Configure live ring + pool on the same DSV4.1 serving and confirm
        // `try_plan_dual_checkpoint` activates straight from the parsed `ChatInput`.
        let mut live_srv = live_dual_checkpoint_serving(16, 128);
        let mut lane = admit_live_lane(
            &mut live_srv,
            (*first.ids).clone(),
            first.structural_shared_boundary,
            first.own_session_boundary,
            first.replay_anchor,
            64,
        );
        let resume = lane.resume;
        let spec = live_srv
            .try_plan_dual_checkpoint(&mut lane, resume, first.own_session_boundary)
            .expect("parsed Aider ChatInput must activate live dual-checkpoint");
        assert_eq!(spec.primary_boundary, first.structural_shared_boundary);
        assert_eq!(spec.secondary_boundary, first.own_session_boundary);
        live_srv.abandon_lane_prefix(&mut lane);
        assert!(live_srv.reserved_snapshots.is_empty());
        drop(serving);
    }

    /// Regression test closing `#2378 rev #9368` NOTE 3:
    /// When early dual publication's cold primary store is suppressed (`stored == false`),
    /// `spec.secondary_slot` is released immediately while `spec.primary_slot`
    /// (`lane.resume.snapshot_slot`) and `lane.prefix_ticket` stay reserved until
    /// decode-end `publish_lane_prefix` closes them (never retrying into an unreserved row).
    #[test]
    fn suppressed_cold_primary_early_publish_keeps_primary_reservation_for_decode_end() {
        let mut serving = live_dual_checkpoint_serving(8, 64);
        // Set cache capacity to 0 pages so cold `prefix_store` suppresses with `capacity`.
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(0);
        }
        let ids: Vec<u32> = (15_000..16_028).collect();
        let mut lane = admit_live_lane(&mut serving, ids, 768, 1_024, 1_026, 32);
        let resume = lane.resume;
        let spec = serving
            .try_plan_dual_checkpoint(&mut lane, resume, 1_024)
            .expect("dual checkpoint planned");
        assert!(serving.reserved_snapshots.contains(&spec.primary_slot));
        assert!(serving.reserved_snapshots.contains(&spec.secondary_slot));

        lane.cache_boundary = 1_024;
        assert!(
            !serving.publish_early_prefill_prefix(&mut lane),
            "0-capacity cache must suppress cold primary store"
        );
        assert!(
            !serving.reserved_snapshots.contains(&spec.secondary_slot),
            "suppressed early dual publish must release secondary_slot immediately"
        );
        assert!(
            serving.reserved_snapshots.contains(&spec.primary_slot),
            "suppressed early cold primary store must keep primary_slot reserved until decode end"
        );
        assert!(
            lane.prefix_ticket.is_some(),
            "suppressed early cold primary store must keep admission ticket open until decode end"
        );

        // Decode-end `publish_lane_prefix` closes the remaining primary reservation cleanly.
        serving.publish_lane_prefix(&mut lane);
        assert!(
            serving.reserved_snapshots.is_empty(),
            "decode-end publish_lane_prefix must release primary_slot cleanly"
        );
        assert!(lane.prefix_ticket.is_none());
    }

    /// Regression test for the `e8b17a30` cold-burst drain slowdown (`Refs #2479`):
    /// When a Turn-1 prompt hits a resident shared preamble (`resume.prefix_len = 1,280`)
    /// and its `structural_shared_boundary` sits only 1–3 pages (`128–384` tokens <
    /// `STRUCTURAL_SHARED_MIN_PAGES * page_tokens = 512`) past `resume.prefix_len`,
    /// `try_plan_dual_checkpoint` MUST decline so the prefill stays a single encoder
    /// ladder instead of splitting into an extra DP4-EP4 lockstep rung + snapshot.
    /// Once the incremental delta reaches `>= 4` pages (`>= 512` new tokens, e.g.
    /// `1,280 -> 1,792`), dual-checkpoint activates normally.
    #[test]
    fn dual_checkpoint_requires_min_incremental_pages_above_resumed_prefix() {
        let mut serving = live_dual_checkpoint_serving(16, 128);
        let page = serving.page_tokens;
        assert_eq!(page, 128);

        // Seed resident 1,280-tok (10-page) shared Aider preamble.
        let preamble: Vec<u32> = (10_000..11_280).collect();
        let mut primer = preamble.clone();
        primer.extend(20_000..20_016);
        primer.push(99_001);
        let mut primer_lane = admit_live_lane(&mut serving, primer, 1_280, 1_280, 1_296, 16);
        primer_lane.cache_boundary = 1_280;
        assert!(serving.publish_early_prefill_prefix(&mut primer_lane));
        serving.publish_lane_prefix(&mut primer_lane);
        drop(primer_lane);
        assert!(serving.reserved_snapshots.is_empty());

        // Turn 1 hitting `1,280` with `structural_shared_boundary` only 1, 2, or 3 pages
        // above `1,280` (`1,408`, `1,536`, `1,664`) must stay single-checkpoint.
        let mut turn1 = preamble.clone();
        turn1.extend(30_000..31_300); // prompt_len = 2,580
        turn1.push(99_001); // prompt_len = 2,581
        for small_primary in [1_408usize, 1_536, 1_664] {
            let mut lane =
                admit_live_lane(&mut serving, turn1.clone(), small_primary, 2_560, 2_580, 64);
            assert_eq!(lane.resume.prefix_len, 1_280);
            let resume = lane.resume;
            assert!(
                serving
                    .try_plan_dual_checkpoint(&mut lane, resume, 2_580)
                    .is_none(),
                "delta {} < 512 tokens above resume.prefix_len=1280 must stay single-checkpoint",
                small_primary - 1_280
            );
            assert_eq!(
                serving.reserved_snapshots.len(),
                1,
                "declined dual-checkpoint must not leak a secondary snapshot slot"
            );
            serving.abandon_lane_prefix(&mut lane);
            assert!(serving.reserved_snapshots.is_empty());
        }

        // Turn 1 with `>= 4` new pages (`1,792 - 1,280 = 512` tokens) qualifies.
        let mut qualifying_lane = admit_live_lane(&mut serving, turn1, 1_792, 2_560, 2_580, 64);
        assert_eq!(qualifying_lane.resume.prefix_len, 1_280);
        let q_resume = qualifying_lane.resume;
        let spec = serving
            .try_plan_dual_checkpoint(&mut qualifying_lane, q_resume, 2_580)
            .expect("delta 512 >= min_structural must activate dual-checkpoint");
        assert_eq!(spec.prefix_len, 1_280);
        assert_eq!(spec.primary_boundary, 1_792);
        assert_eq!(spec.secondary_boundary, 2_580);
        serving.abandon_lane_prefix(&mut qualifying_lane);
        assert!(serving.reserved_snapshots.is_empty());
    }

    #[test]
    fn refused_primary_snapshot_releases_dual_checkpoint_and_increments_telemetry() {
        use ember_core::completion::StateTransferFault;

        let mut serving = live_dual_checkpoint_serving(16, 128);
        let ids: Vec<u32> = (10_000..12_580).collect();
        let mut lane = admit_live_lane(&mut serving, ids, 1_024, 2_560, 2_580, 32);
        let resume = lane.resume;
        let spec = serving
            .try_plan_dual_checkpoint(&mut lane, resume, 2_580)
            .expect("dual-checkpoint activates");
        assert!(serving.reserved_snapshots.contains(&spec.primary_slot));
        assert!(serving.reserved_snapshots.contains(&spec.secondary_slot));
        assert_eq!(serving.metrics.prefix_refused_snapshots, 0);

        let snap0_report = crate::contract_stage::Report {
            graph: "snapshot1".to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 2,
            boundary: Some(spec.primary_boundary),
        };
        let refusal = StateTransferRefusal::Mismatch(StateTransferFault::Consumed {
            recorded: 0,
            expected: spec.primary_boundary as i64,
        });
        let action = serving
            .refuse_batch_state_transfer(
                &mut lane,
                &snap0_report,
                crate::contract_stage::kind::SNAPSHOT,
                refusal,
            )
            .expect("snapshot refusal decision succeeds");
        assert_eq!(action, BatchTransferAction::Ended);
        assert_eq!(lane.cache_boundary, 0);
        assert!(
            lane.dual_checkpoint.is_none(),
            "refused primary snapshot must release dual_checkpoint fail-closed"
        );
        assert!(
            !serving.reserved_snapshots.contains(&spec.secondary_slot),
            "secondary_slot reservation must be released immediately on primary snapshot refusal"
        );
        assert_eq!(
            serving.metrics.prefix_refused_snapshots, 1,
            "DP-EP/single-rank refused snapshot must increment ember_prefix_refused_snapshots_total"
        );
        // Defense in depth: even if a hypothetical later step raised `cache_boundary` to
        // `secondary_boundary`, neither early nor final dual-checkpoint publication can fire
        // and publish the unwritten `primary_slot`.
        lane.done = false;
        lane.stopped = false;
        lane.failure = None;
        lane.cache_boundary = spec.secondary_boundary;
        assert!(serving.publish_dual_checkpoint_early(&mut lane).is_none());
        assert!(!serving.publish_dual_checkpoint_final(&mut lane));
        assert!(
            !serving.cached.iter().any(|e| e.slot == spec.primary_slot),
            "refused primary_slot must never be published into cached"
        );
        serving.abandon_lane_prefix(&mut lane);
        assert!(serving.reserved_snapshots.is_empty());

        // Cross-rank `apply_planned_refusals` (`checkpoints_refused`) must also release
        // `dual_checkpoint` and its secondary reservation fail-closed.
        let ids2: Vec<u32> = (20_000..22_580).collect();
        let mut lane2 = admit_live_lane(&mut serving, ids2, 1_024, 2_560, 2_580, 32);
        let resume2 = lane2.resume;
        let spec2 = serving
            .try_plan_dual_checkpoint(&mut lane2, resume2, 2_580)
            .expect("second dual-checkpoint activates");
        lane2.cache_boundary = spec2.primary_boundary;
        let plan = crate::launch_plan::StepPlan {
            checkpoints_refused: std::collections::BTreeSet::from([lane2.slot]),
            ..Default::default()
        };
        serving.apply_planned_refusals(&plan, std::slice::from_mut(&mut lane2), &mut []);
        assert_eq!(lane2.cache_boundary, 0);
        assert!(lane2.dual_checkpoint.is_none());
        assert!(!serving.reserved_snapshots.contains(&spec2.secondary_slot));
        assert_eq!(serving.metrics.prefix_refused_snapshots, 2);
        serving.abandon_lane_prefix(&mut lane2);
        assert!(serving.reserved_snapshots.is_empty());
    }

    /// Exact reproduction of the `c144204` / `c143955` `Wide restore1 refused (status 3, error 72)`
    /// concurrent cold-wave bug (`restore-repro` 4,310-token prompts sharing a leading system prompt):
    ///
    /// Three cold sessions on the same rank share `structural_shared_boundary = 2,048` and each has
    /// a distinct unaligned `4,310`-token prompt (`tail_block = 33, tail_rem = 86`). All three plan
    /// dual checkpoints in the same wave before any finishes prefill:
    /// - Session 1 publishes `(primary_1, 2048)` and `(secondary_1, 4310)` early.
    /// - Sessions 2 & 3 see `2048` already resident (`equal_span`) in `publish_dual_checkpoint_early`
    ///   and MUST defer to `publish_dual_checkpoint_final` while keeping both slots reserved and
    ///   `lane.pool_lease` intact for active GPU decode.
    /// - At decode end, `publish_dual_checkpoint_final` releases duplicate `primary_2`/`primary_3`
    ///   and salvages genuine `secondary_2`/`secondary_3` (`Consumed == 4310`) chained under
    ///   `primary_1` (`2048`) with zero duplicate KV pages.
    /// - Every resident entry's `key.span()` MUST strictly equal GPU `Consumed[entry.slot]`
    ///   (never publishing `primary_slot` with `secondary_boundary`).
    #[test]
    fn concurrent_cold_wave_dual_checkpoint_defers_equal_primary_and_salvages_secondary_without_slot_mismatch(
    ) {
        let mut serving = live_dual_checkpoint_serving(16, 256);
        serving.max_tokens = 32_768;
        serving.page_table_reach = 256;
        if let Some(backed) = serving.backed.as_mut() {
            backed.pages = backed.pages.max(256);
        }
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(256);
            boot.context.context_tokens = 32_768;
        }
        let page = serving.page_tokens;
        assert_eq!(page, 128);

        let shared_sys: Vec<u32> = (10_000..12_048).collect(); // 2,048 tokens (16 whole pages)
        let make_turn1 = |tag: u32| -> Vec<u32> {
            let mut ids = shared_sys.clone();
            // Distinct unaligned user turn reaching exact 4,310 tokens (33*128 + 86).
            ids.extend((0..2_262u32).map(|i| tag * 10_000 + i));
            assert_eq!(ids.len(), 4_310);
            ids
        };
        let ids1 = make_turn1(3);
        let ids2 = make_turn1(4);
        let ids3 = make_turn1(5);

        // Admit all 3 sessions in the SAME cold wave before any publishes.
        let mut lane1 = admit_live_lane(&mut serving, ids1.clone(), 2_048, 4_310, 4_310, 64);
        let mut lane2 = admit_live_lane(&mut serving, ids2.clone(), 2_048, 4_310, 4_310, 64);
        let mut lane3 = admit_live_lane(&mut serving, ids3.clone(), 2_048, 4_310, 4_310, 64);
        lane1.state_arm = StateArm::Speculative;
        lane2.state_arm = StateArm::Speculative;
        lane3.state_arm = StateArm::Speculative;
        assert_eq!(lane1.resume.prefix_len, 0);
        assert_eq!(lane2.resume.prefix_len, 0);
        assert_eq!(lane3.resume.prefix_len, 0);

        let r1 = lane1.resume;
        let r2 = lane2.resume;
        let r3 = lane3.resume;
        let spec1 = serving
            .try_plan_dual_checkpoint(&mut lane1, r1, 4_310)
            .expect("lane1 dual checkpoint");
        let spec2 = serving
            .try_plan_dual_checkpoint(&mut lane2, r2, 4_310)
            .expect("lane2 dual checkpoint");
        let spec3 = serving
            .try_plan_dual_checkpoint(&mut lane3, r3, 4_310)
            .expect("lane3 dual checkpoint");

        // Model GPU `state_pool[row].consumed_tokens` stamped by `snapshot1 #1` and `snapshot1 #2`.
        let mut gpu_consumed = std::collections::BTreeMap::<i64, usize>::new();
        for (lane, spec) in [
            (&mut lane1, spec1),
            (&mut lane2, spec2),
            (&mut lane3, spec3),
        ] {
            gpu_consumed.insert(spec.primary_slot, spec.primary_boundary);
            gpu_consumed.insert(spec.secondary_slot, spec.secondary_boundary);
            lane.cache_boundary = spec.secondary_boundary;
        }
        let lane2_lease_pages_before = lane2.pool_lease.as_ref().expect("lane2 lease").len();

        // Session 1 finishes prefill first and publishes both `(primary_1, 2048)` & `(secondary_1, 4310)`.
        assert!(serving.publish_early_prefill_prefix(&mut lane1));
        assert_eq!(lane1.early_prefix_slot, Some(spec1.secondary_slot));

        // Sessions 2 & 3 finish prefill while still decoding: `2048` is already resident (`equal_span`),
        // so early publish MUST defer to `publish_dual_checkpoint_final` without dropping decode pages
        // or releasing `secondary_slot` / clearing `lane.dual_checkpoint`.
        assert!(
            !serving.publish_early_prefill_prefix(&mut lane2),
            "lane2 with already-resident primary_boundary must defer early dual publication"
        );
        assert!(lane2.dual_checkpoint.is_some());
        assert!(lane2.early_prefix_slot.is_none());
        assert!(serving.reserved_snapshots.contains(&spec2.primary_slot));
        assert!(serving.reserved_snapshots.contains(&spec2.secondary_slot));
        assert_eq!(
            lane2.pool_lease.as_ref().expect("lane2 lease").len(),
            lane2_lease_pages_before,
            "deferred lane2 must keep all active decode KV pages leased during decode"
        );

        assert!(
            !serving.publish_early_prefill_prefix(&mut lane3),
            "lane3 with already-resident primary_boundary must defer early dual publication"
        );
        assert!(lane3.dual_checkpoint.is_some());
        assert!(serving.reserved_snapshots.contains(&spec3.primary_slot));
        assert!(serving.reserved_snapshots.contains(&spec3.secondary_slot));

        // Decode finishes for all 3 lanes.
        serving.publish_lane_prefix(&mut lane1);
        serving.publish_lane_prefix(&mut lane2);
        serving.publish_lane_prefix(&mut lane3);

        assert!(
            serving.reserved_snapshots.is_empty(),
            "all primary and secondary reservations must be released: {:?}",
            serving.reserved_snapshots
        );
        assert_eq!(serving.prefix_hook.metrics().open_tickets, 0);

        // HARD GPU INVARIANT: every cached entry's span MUST match the exact GPU `Consumed[slot]`!
        assert_eq!(
            serving.cached.len(),
            4,
            "expected 1 shared primary (2048) + 3 distinct exact-end secondaries (4310), got {:?}",
            serving
                .cached
                .iter()
                .map(|e| (e.slot, e.key.span(), e.parent_slot()))
                .collect::<Vec<_>>()
        );
        for entry in &serving.cached {
            assert_eq!(
                gpu_consumed.get(&entry.slot).copied(),
                Some(entry.key.span()),
                "cache entry slot={} advertises span={} but GPU state_pool[slot].consumed_tokens={:?} \
                 (would cause restore1 status 3, error 72!)",
                entry.slot,
                entry.key.span(),
                gpu_consumed.get(&entry.slot)
            );
        }
        // Sessions 2 & 3's genuine secondary slots must chain under Session 1's shared primary (0 dup pages).
        let e2 = serving
            .cached
            .iter()
            .find(|e| e.slot == spec2.secondary_slot)
            .expect("lane2 secondary_slot must be salvaged");
        let e3 = serving
            .cached
            .iter()
            .find(|e| e.slot == spec3.secondary_slot)
            .expect("lane3 secondary_slot must be salvaged");
        assert_eq!(e2.parent_slot(), Some(spec1.primary_slot));
        assert_eq!(e3.parent_slot(), Some(spec1.primary_slot));
        assert_eq!(
            e2.lease.as_ref().expect("e2 delta lease").len(),
            (4_310 / page) - (2_048 / page),
            "salvaged secondary_2 must hold only delta pages above shared primary"
        );
        assert_eq!(
            e3.lease.as_ref().expect("e3 delta lease").len(),
            (4_310 / page) - (2_048 / page),
            "salvaged secondary_3 must hold only delta pages above shared primary"
        );
        assert!(
            !serving.cached.iter().any(|e| e.slot == spec2.primary_slot),
            "duplicate primary_2 must never be published"
        );
        assert!(
            !serving.cached.iter().any(|e| e.slot == spec3.primary_slot),
            "duplicate primary_3 must never be published"
        );

        // Turn 2 for all 3 sessions hits exact 4,310 on its genuine secondary row (Consumed == 4310).
        for (ids, want_slot) in [
            (&ids1, spec1.secondary_slot),
            (&ids2, spec2.secondary_slot),
            (&ids3, spec3.secondary_slot),
        ] {
            let mut turn2 = ids.clone();
            turn2.extend(90_000..90_400);
            let adm = admit_test(&mut serving, &turn2, 64);
            assert_eq!(adm.resume.prefix_len, 4_310, "view={:?}", adm.view);
            assert_eq!(adm.resume.prefix_slot, want_slot);
            assert_eq!(gpu_consumed.get(&adm.resume.prefix_slot), Some(&4_310));
            serving.prefix_abandon(adm.ticket, adm.resume.prefix_slot, adm.resume.snapshot_slot);
        }
        assert!(serving.reserved_snapshots.is_empty());
    }

    /// Defense-in-depth regression test:
    /// When early cold dual-checkpoint publication suppresses `primary_ok == false` for a
    /// non-redundancy reason (transient `capacity_pages = Some(0)`) and releases `secondary_slot`
    /// while keeping `primary_slot` reserved for decode end, `lane.cache_boundary` MUST be clamped
    /// to `spec.primary_boundary`. Even if capacity recovers before decode end, `publish_lane_prefix`
    /// may only publish `(spec.primary_slot, spec.primary_boundary)` — NEVER `spec.secondary_boundary`.
    #[test]
    fn suppressed_cold_primary_early_publish_clamps_boundary_to_primary_when_capacity_recovers() {
        let mut serving = live_dual_checkpoint_serving(8, 64);
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(0);
        }
        let ids: Vec<u32> = (15_000..16_050).collect(); // 1,050 tokens (unaligned exact end)
        let mut lane = admit_live_lane(&mut serving, ids, 768, 1_050, 1_050, 32);
        let resume = lane.resume;
        let spec = serving
            .try_plan_dual_checkpoint(&mut lane, resume, 1_050)
            .expect("dual checkpoint planned");
        lane.cache_boundary = 1_050;

        assert!(!serving.publish_early_prefill_prefix(&mut lane));
        assert!(!serving.reserved_snapshots.contains(&spec.secondary_slot));
        assert!(serving.reserved_snapshots.contains(&spec.primary_slot));
        assert_eq!(
            lane.cache_boundary, spec.primary_boundary,
            "suppressed early cold primary store must clamp cache_boundary down to primary_boundary"
        );

        // Capacity recovers before decode finishes.
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(64);
        }
        serving.publish_lane_prefix(&mut lane);
        assert!(serving.reserved_snapshots.is_empty());
        let stored = serving
            .cached
            .iter()
            .find(|e| e.slot == spec.primary_slot)
            .expect("primary_slot may publish once capacity recovers");
        assert_eq!(
            stored.key.span(),
            spec.primary_boundary,
            "primary_slot must only ever advertise primary_boundary (768), never secondary_boundary (1050)"
        );
    }

    /// Fail-closed regression test covering:
    /// 1. `lane.hit_refused` blocks `try_plan_dual_checkpoint` AND zeroes `cache_boundary` in
    ///    `publish_dual_checkpoint_final` so `publish_lane_prefix` cannot publish `primary_slot`
    ///    at `secondary_boundary`.
    /// 2. `prefix_len > 0` dual-checkpoint whose `primary_boundary` is suppressed (`equal_span`)
    ///    zeroes `cache_boundary` and releases `secondary_slot` without falling through to a
    ///    mismatched store on an unreserved `primary_slot`.
    #[test]
    fn dual_checkpoint_hit_refused_and_prefix_hit_primary_failure_fail_closed() {
        let mut serving = live_dual_checkpoint_serving(16, 128);

        // 1a. `try_plan_dual_checkpoint` declines when `lane.hit_refused == true`.
        let ids_refused: Vec<u32> = (30_000..32_050).collect();
        let mut refused_lane = admit_live_lane(&mut serving, ids_refused, 1_024, 2_050, 2_050, 32);
        refused_lane.hit_refused = true;
        let r = refused_lane.resume;
        assert!(
            serving
                .try_plan_dual_checkpoint(&mut refused_lane, r, 2_050)
                .is_none(),
            "hit_refused lane must not plan a dual checkpoint"
        );
        serving.abandon_lane_prefix(&mut refused_lane);
        assert!(serving.reserved_snapshots.is_empty());

        // 1b. If `hit_refused` is set after planning, `publish_dual_checkpoint_final` zeroes
        // `cache_boundary` so `publish_lane_prefix` does not publish `primary_slot` at `2_050`.
        let ids_late: Vec<u32> = (35_000..37_050).collect();
        let mut late_lane = admit_live_lane(&mut serving, ids_late, 1_024, 2_050, 2_050, 32);
        let r_late = late_lane.resume;
        let spec_late = serving
            .try_plan_dual_checkpoint(&mut late_lane, r_late, 2_050)
            .expect("dual checkpoint planned");
        late_lane.cache_boundary = spec_late.secondary_boundary;
        late_lane.hit_refused = true;
        serving.publish_lane_prefix(&mut late_lane);
        assert!(serving.reserved_snapshots.is_empty());
        assert!(
            !serving.cached.iter().any(|e| e.slot == spec_late.primary_slot),
            "hit_refused dual-checkpoint lane must never publish primary_slot at secondary_boundary"
        );

        // 2. Hit extension (`prefix_len = 512 > 0`) with dual-checkpoint where `primary_boundary`
        // (1,024) becomes resident before early publish: primary fails `equal_span`, secondary is
        // released, `cache_boundary` is zeroed, and decode-end `publish_lane_prefix` never stores
        // an unreserved `primary_slot` at `secondary_boundary` (2,050).
        let shared: Vec<u32> = (40_000..41_024).collect(); // 1,024 tokens
        let mut seed_short = shared[..512].to_vec();
        seed_short.extend(50_000..50_020);
        let mut l_short = admit_live_lane(&mut serving, seed_short, 0, 512, 512, 16);
        l_short.cache_boundary = 512;
        assert!(serving.publish_early_prefill_prefix(&mut l_short));
        serving.publish_lane_prefix(&mut l_short);

        let mut ext_ids = shared.clone();
        ext_ids.extend(60_000..61_026); // 2,050 tokens
        let mut l_ext = admit_live_lane(&mut serving, ext_ids, 1_024, 2_050, 2_050, 32);
        assert_eq!(l_ext.resume.prefix_len, 512);
        let r_ext = l_ext.resume;
        let spec_ext = serving
            .try_plan_dual_checkpoint(&mut l_ext, r_ext, 2_050)
            .expect("prefix_len=512 -> primary=1024 qualifies for dual checkpoint");

        // Another sibling publishes exact `1,024` while `l_ext` prefills.
        let mut seed_1024 = shared.clone();
        seed_1024.extend(55_000..55_020);
        let mut l_1024 = admit_live_lane(&mut serving, seed_1024, 0, 1_024, 1_024, 16);
        l_1024.cache_boundary = 1_024;
        serving.publish_lane_prefix(&mut l_1024);

        l_ext.cache_boundary = spec_ext.secondary_boundary;
        assert!(!serving.publish_early_prefill_prefix(&mut l_ext));
        assert_eq!(l_ext.cache_boundary, 0);
        assert!(!serving.reserved_snapshots.contains(&spec_ext.primary_slot));
        assert!(!serving
            .reserved_snapshots
            .contains(&spec_ext.secondary_slot));
        // Simulate a concurrent lane reusing `spec_ext.primary_slot` while `l_ext`
        // finishes decoding, AND verify that even if `early_prefix_slot` is absent
        // (e.g. `prefix_slot` could not be re-pinned), decode-end `publish_lane_prefix`
        // neither publishes `spec_ext.primary_slot` at `2_050` nor steals the other
        // lane's fresh reservation.
        let mut l_ext_unpinned = l_ext;
        if let Some(slot) = l_ext_unpinned.early_prefix_slot.take() {
            serving.release_prefix(slot);
            l_ext_unpinned.resume.prefix_slot = -1;
            l_ext_unpinned.resume.snapshot_slot = -1;
        }
        serving.reserved_snapshots.insert(spec_ext.primary_slot);
        serving.publish_lane_prefix(&mut l_ext_unpinned);
        assert!(
            serving.reserved_snapshots.contains(&spec_ext.primary_slot),
            "decode-end publish_lane_prefix must not steal another lane's reused primary_slot"
        );
        serving.reserved_snapshots.remove(&spec_ext.primary_slot);
        assert!(serving.reserved_snapshots.is_empty());
        assert!(
            !serving
                .cached
                .iter()
                .any(|e| e.slot == spec_ext.primary_slot),
            "unreserved primary_slot must never be published at secondary_boundary"
        );

        // 3. A `prefix_len > 0` dual-checkpoint lane whose restored `prefix_slot`
        // becomes poisoned mid-prefill defers early publication so its KV pages
        // remain pinned until decode finishes.
        let mut poisoned_ids = shared.clone();
        poisoned_ids.extend(70_000..71_026);
        let mut l_pois = admit_live_lane(&mut serving, poisoned_ids, 1_024, 2_050, 2_050, 32);
        assert_eq!(l_pois.resume.prefix_len, 1_024);
        // Re-admit a 512-hit lane by using a distinct middle segment above 512:
        serving.abandon_lane_prefix(&mut l_pois);
        let mut poisoned_ids2 = shared[..512].to_vec();
        poisoned_ids2.extend(72_000..73_538); // 2,050 tokens, hits 512
        let mut l_pois2 = admit_live_lane(&mut serving, poisoned_ids2, 1_024, 2_050, 2_050, 32);
        assert_eq!(l_pois2.resume.prefix_len, 512);
        let p_slot = l_pois2.resume.prefix_slot;
        let r_pois = l_pois2.resume;
        let spec_pois = serving
            .try_plan_dual_checkpoint(&mut l_pois2, r_pois, 2_050)
            .expect("poisoned-parent test dual checkpoint");
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == p_slot)
            .expect("prefix entry resident")
            .poisoned = true;
        l_pois2.cache_boundary = spec_pois.secondary_boundary;
        assert!(!serving.publish_early_prefill_prefix(&mut l_pois2));
        assert!(
            l_pois2.dual_checkpoint.is_some(),
            "poisoned prefix_slot must defer early dual publication until decode end"
        );
        assert!(
            serving.cached.iter().any(|e| e.slot == p_slot && e.in_use),
            "poisoned prefix_slot must stay pinned while lane is still decoding"
        );
        serving.abandon_lane_prefix(&mut l_pois2);
        assert!(serving.reserved_snapshots.is_empty());
        assert!(
            serving.cached.iter().all(|e| e.slot != p_slot),
            "poisoned prefix_slot retires cleanly once lane abandons"
        );
    }

    #[test]
    fn reserve_opportunistic_secondary_slot_syncs_index_and_skips_occupied_rows() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 5);
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        // Occupy slots 1 and 2 via cached entries, then dirty the ring via DerefMut
        // so `resident_chain_index` starts unsynced before reservation.
        for (slot, start_tok) in [(1_i64, 10_u32), (2_i64, 50_u32)] {
            let ids = Arc::new((start_tok..start_tok + 9).collect::<Vec<u32>>());
            let mut lease = pool.lease(3).expect("lease 3");
            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
            assert!(serving.prefix_store_with_dense_and_salt_shared(
                &ids,
                8,
                8,
                false,
                slot,
                0,
                &pages,
                Some(&mut lease),
                pages.len(),
                StateArm::Dense,
                &[],
                false,
                false,
                None,
            ));
        }
        // Force an untracked ring epoch bump so ensure_synced must rebuild.
        let _ = serving.cached.len();
        serving.cached.iter_mut().for_each(|_| {});
        assert!(!serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));

        // Slot 1 & 2 are cached, slot 3 is excluded -> must skip 1, 2, 3 and pick 4
        // (with slot 5 remaining free so `free_count >= 2`).
        serving.next_slot = 1;
        let picked = serving.reserve_opportunistic_secondary_snapshot_slot(3);
        assert_eq!(picked, Some(4));
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));
        // Now only slot 5 is free (< 2 free slots) -> must decline.
        assert_eq!(
            serving.reserve_opportunistic_secondary_snapshot_slot(3),
            None
        );
    }
}
