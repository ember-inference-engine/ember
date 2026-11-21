//! The prefix-cache admission glue: the `Serving` methods that admit, store,
//! extend and retire a resident prefix checkpoint, their page-list helpers and
//! the test-only historical page paths; moved out of `serve.rs` unchanged
//! (wave 1, the remainder of the cache glue).
use super::*;
/// Check that a pooled lane's staged list is exactly the ownership it is about
/// to exercise: the pinned entry's stored ids followed by the lane's own lease.
///
/// A hit composes `entry.pages ++ suffix lease`; a miss stages its whole lease.
/// Admission may rewrite a hit's `resume` to a miss, but that must never leave a
/// composed hit list behind: staging it would write the previous source's prefix
/// and hand `prefix_store` page ids that disagree with the lane's suffix-only
/// lease. This runs after every admission repair and before any prefetch.
pub(crate) fn verify_pooled_stage(
    page_tokens: usize,
    resume: &crate::contract_stage::Resume,
    entry_pages: &[i32],
    staged: &[i32],
    lease: &ember_core::PageLease,
) -> anyhow::Result<()> {
    let restored = resume.prefix_len / page_tokens.max(1);
    if entry_pages.len() != restored {
        anyhow::bail!(
            "a pooled lane advertises {restored} prefix page(s) but its source entry \
             holds {}; refusing to stage a stale page list",
            entry_pages.len()
        );
    }
    if staged.len() != entry_pages.len().saturating_add(lease.len()) {
        anyhow::bail!(
            "a pooled lane staged {} page(s), not its {} prefix page(s) plus {} lease page(s)",
            staged.len(),
            entry_pages.len(),
            lease.len()
        );
    }
    if staged[..entry_pages.len()] != *entry_pages {
        anyhow::bail!("a pooled lane staged prefix ids that are not its source entry's ids");
    }
    if !staged[entry_pages.len()..]
        .iter()
        .copied()
        .eq(lease.pages().iter().map(|page| *page as i32))
    {
        anyhow::bail!("a pooled lane staged suffix ids that are not its lease's ids");
    }
    Ok(())
}

/// Collect the page-tag checks for the rows of `inflight` that are still live.
///
/// The expected tag is captured at launch time (`DenseInflight::prefix_tags` /
/// `lease_tags`), not looked up here: that is what makes a re-lease after the
/// launch observable. A hit splits its staged list at the prefix page count;
/// the prefix half belongs to the pinned cache entry and the suffix half to the
/// lane's own lease. A miss has no prefix half. `row` is the launch row, which
/// is what a batch trace and the completion record call the row; the second
/// return value maps it to the lane's current position in `live` (a row whose
/// lane left `live` has no checks and a `None` entry).
pub(crate) fn collect_page_tag_checks(
    page_tokens: usize,
    inflight: &DenseInflight,
    live: &[Live],
) -> Result<(Vec<PageTagCheck>, Vec<Option<usize>>)> {
    let pages: usize = live
        .iter()
        .filter(|lane| inflight.row_for(lane).is_some())
        .map(|lane| lane.pages.len())
        .sum();
    let mut checks = Vec::with_capacity(pages);
    let mut row_to_live = vec![None; inflight.slots.len()];
    for (index, lane) in live.iter().enumerate() {
        let Some(row) = inflight.row_for(lane) else {
            continue;
        };
        let page_tokens = page_tokens.max(1);
        let restored = lane.resume.prefix_len / page_tokens;
        if restored > lane.pages.len() {
            anyhow::bail!(
                "a pooled lane advertises {restored} prefix page(s) but stages only {}; \
                 cannot tag-check the row",
                lane.pages.len()
            );
        }
        let prefix_tag = *inflight.prefix_tags.get(row).ok_or_else(|| {
            anyhow::anyhow!("inflight row {row} has no prefix tag (row/slots disagree)")
        })?;
        let lease_tag = *inflight.lease_tags.get(row).ok_or_else(|| {
            anyhow::anyhow!("inflight row {row} has no lease tag (row/slots disagree)")
        })?;
        for &page in &lane.pages[..restored] {
            checks.push(PageTagCheck {
                row,
                slot: lane.slot,
                page: page as u64,
                expected: prefix_tag,
            });
        }
        for &page in &lane.pages[restored..] {
            checks.push(PageTagCheck {
                row,
                slot: lane.slot,
                page: page as u64,
                expected: lease_tag,
            });
        }
        row_to_live[row] = Some(index);
    }
    Ok((checks, row_to_live))
}

/// Compose a request's staged page list from a hit's prefix ids and a fresh
/// suffix lease. Pure so the non-contiguous restore is testable without a
/// device or a `Serving`.
pub(crate) fn compose_pool_window(
    page_tokens: usize,
    resume: &crate::contract_stage::Resume,
    prefix_pages: &[i32],
    admission: KvPoolAdmission,
) -> anyhow::Result<(Vec<i32>, ember_core::PageLease)> {
    let restored = resume.prefix_len / page_tokens.max(1);
    if restored == 0 {
        return Ok((admission.ids, admission.lease));
    }
    if prefix_pages.len() != restored {
        anyhow::bail!(
            "a hit pins {} prefix page(s) but advertises {}; refusing to stage a short table",
            prefix_pages.len(),
            restored
        );
    }
    // `admission` holds only the suffix on a hit: the entry already owns the
    // prefix ids, so the pool never reserves a second copy.
    let mut pages = prefix_pages.to_vec();
    pages.extend_from_slice(&admission.ids);
    Ok((pages, admission.lease))
}

impl Serving {
    /// Compose a restore's page list from the pinned entry's ids and the
    /// suffix lease admission already took.
    ///
    /// A miss stages its whole lease unchanged. A hit puts the entry's stored
    /// prefix ids first (the entry owns them, not this request) and appends the
    /// suffix ids leased at admission: the pool never reserved a second copy of
    /// the prefix, so nothing is split or returned here. The composed list has
    /// exactly the request's page count, with arbitrary physical ids in token
    /// order.
    pub(super) fn compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> anyhow::Result<(Vec<i32>, ember_core::PageLease)> {
        let prefix_pages = self
            .cached
            .iter()
            .find(|entry| entry.slot == resume.prefix_slot)
            .map(|entry| entry.pages.clone())
            .unwrap_or_default();
        compose_pool_window(self.page_tokens, resume, &prefix_pages, admission)
    }

    pub(super) fn fresh_snapshot_slot(
        &mut self,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> Result<i64, PrefixNoRow> {
        let mut released = Vec::new();
        let (slot, removed) = self
            .snapshot_ring(&mut released)
            .fresh_slot(lives, lane, ids, budget, page_base);
        self.clear_released_entries(released);
        if removed > 0 {
            self.prefix_hook.invalidated(removed as u64);
        }
        slot.ok_or(PrefixNoRow)
    }

    /// One real prefix decision for one real request.
    ///
    /// The policy decides first, from the route and the request facts. Only an
    /// eligible decision reaches the PX1 key comparison; a policy refusal or
    /// bypass, an incomplete package identity, an identity mismatch, an
    /// in-use source or a page-window mismatch all produce a fresh full prefill
    /// with a typed reason. A hit is pinned before its snapshot row is allocated
    /// so ring reclamation cannot take the source the restore will read.
    ///
    /// Every request that receives an admission gets exactly one PX2 ticket;
    /// no counter moves until the caller confirms a hit or a completed miss.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            1,
        )
    }

    /// [`Self::prefix_admit`] with the prefill cohort this request is being
    /// admitted into. Within the mask limit a dense checkpoint cannot
    /// supply the speculative state, so leave it resident for another
    /// reader. Above the limit use the ordinary cache eligibility rules.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_cohort(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        cohort: usize,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let result = self.prefix_admit_inner(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            self.mtp && self.mtp_costs.mask_includes(cohort),
            false,
        );
        self.note_session_admission(ids, &result);
        result
    }

    /// The single-request admission, with the request-level test switches
    /// (`--allow-test-requests`, `serve/test_requests.rs`).
    ///
    /// `test.bypasses_cache()` is PX3's `user_opt_out`: the policy decides
    /// before any key lookup, so the request reads neither a resident entry nor
    /// the disk tier. The fresh ticket it receives is closed by the finalizer
    /// without a store (`publish_request_prefix`), so the request leaves no
    /// entry behind either.
    ///
    /// `dense_reader` keeps the cohort mask's ordinary term and clears it only
    /// for a request forced onto the dense ladder: that request prefills
    /// ordinary execution bytes, so a dense-staged entry is its own arm, not
    /// the `arm` miss a sidecar prefiller must take. A request without the
    /// switch keeps exactly the pre-existing mask result.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_single(
        &mut self,
        route: PrefixRoute,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        allow_hit: bool,
        test: TestControls,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let result = self.prefix_admit_inner(
            route,
            &[],
            0,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            0,
            allow_hit,
            self.mtp && (1..=self.mtp_costs.cohort_mask_limit).contains(&1) && !test.forces_dense(),
            test.bypasses_cache(),
        );
        self.note_session_admission(ids, &result);
        result
    }

    /// The session-cache admission counters every successful admission moves.
    fn note_session_admission(
        &mut self,
        ids: &[u32],
        result: &Result<PrefixAdmission, PrefixNoRow>,
    ) {
        if !self.session_cache {
            return;
        }
        if let Ok(admission) = result {
            let hit = admission.resume.prefix_len;
            self.metrics.session_hit_tokens += hit as u64;
            self.metrics.session_miss_tokens += ids.len().saturating_sub(hit) as u64;
            self.metrics.session_suffix_tokens += ids.len().saturating_sub(hit) as u64;
            if hit > 0 {
                self.metrics.session_admission_hits += 1;
            } else {
                self.metrics.session_admission_misses += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_inner(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        dense_reader: bool,
        opt_out: bool,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        // Flare's row epoch belongs to the physical request slot, so a wave
        // admitting slots 0 and 1 stages generation 1 in both rows. Every
        // caller passes that slot: the continuous boundary and the replacement
        // path pass a freed slot, a wave's initial admission passes the next
        // dense position, a mid-wave refill also passes a freed slot (wave mode
        // removes a finished lane from `lives` without renumbering, then hands
        // `free_slot_for_lanes`'s lowest hole to `admit_one`), and a single
        // request passes 0 before it has a lane.
        //
        // `lives` is NOT slot-dense whenever it has a hole: a finished lane
        // leaves one in both admission modes, and indexing `lives` with that
        // slot names a different live lane whenever a hole sits below a
        // survivor. Drawing that survivor's counter gave the joiner an epoch
        // the freed slot's device `Generation[slot]` had already passed, so
        // admission could not advance the row and the sampling prefill
        // published nothing. The lane's own physical slot is the
        // key.
        let request_slot = lane as i64;
        // Reuse off: today's inert path, no policy, no ticket, no prefix metric.
        if !self.prefix_cache {
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                None,
                snapshot_slot,
                fresh_page_base,
                None,
            ));
        }
        let facts = prefix_request_facts(
            ids.len(),
            streaming,
            images.len(),
            audio,
            self.kv_pool.is_some(),
            self.page_tokens,
            self.context_limit_tokens(),
            budget,
            ownership,
            opt_out,
        );
        // An MTP boot can only restore a package that declares a restore
        // graph. Without one an entry could still exist (a dense lane wrote
        // it), and both the speculative and dense resume ladders would then
        // fail at their first rung. Bypass every hit instead; a fresh request
        // still runs its ordinary ladder.
        let decision = if self.mtp && !self.prefix_restore_graph_declared() {
            PolicyDecision::Bypass(policy::BypassReason::NoRestoreGraph)
        } else {
            prefix_decision(route, &facts, true)
        };
        match decision {
            PolicyDecision::Eligible => {}
            PolicyDecision::Bypass(_) => self.prefix_hook.note_bypass(decision.code()),
            PolicyDecision::Refused(_) => self.prefix_hook.note_refusal(decision.code()),
        }
        // The wave/join admission plan owns the hit decision. A rank that
        // reported a hit its peers did not has already been outvoted; the miss
        // path here allocates its own window and runs the full ladder, which is
        // exactly the ladder a rank without the prefix runs.
        //
        // SIM4: a configured replay can make this rank's lookup return a miss
        // at one admission, overriding the hit the plan allowed.
        #[cfg(test)]
        let allow_hit = crate::serve::sim4::cache_lookup_allows_hit(allow_hit);
        if decision.is_eligible() && !allow_hit {
            self.prefix_hook.note_refusal("plan");
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            let ticket = self.prefix_hook.grant_fresh();
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                Some(ticket),
                snapshot_slot,
                fresh_page_base,
                Some(PrefixDecisionView {
                    decision: "miss",
                    reason: "plan",
                }),
            ));
        }

        // A live hit for an eligible request with complete identity and a whole,
        // page-covering cached span.
        if decision.is_eligible() {
            // The boot identity must be complete before any lookup. The
            // optional block index and the boot borrow live inside
            // `resident_prefix_lookup`, so a disk restore can take `&mut self`
            // between the two lookups without holding either across it.
            if self.prefix_boot.is_none() {
                self.prefix_hook.note_refusal("identity");
                let snapshot_slot =
                    self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
                let ticket = self.prefix_hook.grant_fresh();
                return Ok(fresh_prefix_admission(
                    self.admission_epoch(request_slot),
                    Some(ticket),
                    snapshot_slot,
                    fresh_page_base,
                    Some(PrefixDecisionView {
                        decision: "miss",
                        reason: "identity",
                    }),
                ));
            };
            let render = prefix_render(reasoning_expected, &self.render);
            // A re-sent conversation continues the previous render's whole-block
            // prefix; build the live chain from it so this admission hashes only
            // its own blocks (4.65 ms of whole-prompt hashing at 164k before
            // this). The empty-token key carries the same domain as the live
            // prompt's key, which is why it can supply the chain's domain. The
            // persistent tier does not reuse it: its file names are world-level,
            // so a memory miss rebuilds the span under the world package.
            let chain = if self.session_cache {
                self.prefix_boot.as_ref().map(|boot| {
                    let domain = boot.key(Vec::new(), render).domain_digest();
                    self.prompt_tokens
                        .borrow_mut()
                        .chain_for(ids, self.page_tokens.max(1), domain)
                })
            } else {
                None
            };
            let mut lookup =
                self.resident_prefix_lookup(ids, render, chain.clone(), budget, dense_reader);
            // A memory miss is the one place the disk tier is read. Only a
            // genuine no-candidate miss (`prefix`/`identity`) may restore: an
            // `in_use`, `arm` or `mode` refusal names a resident entry this
            // request cannot use, and restoring a second copy would churn the
            // ring for a span the resident one already covers.
            if lookup.index.is_none()
                && allow_hit
                && self.checkpoint_store.is_some()
                && matches!(lookup.reason, "prefix" | "identity")
                && self.restore_persisted_prefix(ids, render, lives, budget)
            {
                lookup = self.resident_prefix_lookup(ids, render, chain, budget, dense_reader);
            }
            if let Some(reason) = self
                .prefix_boot
                .as_ref()
                .and_then(|boot| boot.unknown_reason())
            {
                self.prefix_hook.note_refusal(reason);
            } else {
                let mut miss_reason = lookup.reason;
                if let Some(index) = lookup.index {
                    // The cached entry owns only its stored prefix pages. The
                    // request's longer window is read from that source and its
                    // suffix is owned independently: `lease_admission` validates
                    // it against live lanes and the backing, and evicts only
                    // entries whose stored bytes it actually overwrites.
                    let source = &self.cached[index];
                    let window = restore_destination(
                        source,
                        ids.len(),
                        budget,
                        self.page_tokens,
                        self.backed_pages(),
                    );
                    // The source's own snapshot state is what this restore
                    // reads: no destination page may alias it. A pooled entry
                    // has an id list rather than a range, and it intersects a
                    // live lane only if both leases name the same id -- which
                    // the pool cannot grant twice. Checked before pinning so a
                    // rejected hit releases nothing.
                    let source_pooled = !source.pages.is_empty();
                    let source_state_conflicts = window.is_none_or(|window| {
                        if source_pooled {
                            // Dedicated snapshot rows have no KV alias, and the
                            // composed page list is the source's own ids plus a
                            // disjoint suffix.
                            false
                        } else {
                            range_overlaps_alias(
                                window.page_base,
                                window.total_pages,
                                &source.snapshot_pages,
                            )
                        }
                    });
                    // A pooled source is an exact id list, so the legacy
                    // base/page window arithmetic does not apply. No other
                    // lane can own a source id: the entry holds those ids
                    // through its own lease, and every live lease is disjoint.
                    // A hit's composed window starts with the ids of the entry
                    // it restores (read-only); only its suffix lease is owned.
                    // Comparing the source against the whole composed list made
                    // a lane reading a shared head look like the head's owner,
                    // so the next conversation with that head was refused as
                    // `window_overlap` and prefilled it (the C4 misses).
                    // Compare the owned suffix only; the id check remains as a
                    // pool-alias defence. A legacy source still needs the whole
                    // destination window checked against the wave (M3).
                    let lane_conflicts = if source_pooled {
                        lives.iter().any(|lane| {
                            !lane.pages.is_empty()
                                && source.owns_any(live_owned_pages(lane, self.page_tokens))
                        })
                    } else {
                        let live_windows: Vec<(i64, usize)> = lives
                            .iter()
                            .map(|lane| {
                                let pages = if lane.pages.is_empty() {
                                    page_count_for(self.page_tokens, lane.ids.len(), lane.budget)
                                } else {
                                    lane.pages.len()
                                };
                                (lane.resume.page_base, pages)
                            })
                            .collect();
                        // A hit may be adjacent to a live lane, but it may not
                        // share a page with one: the whole destination window
                        // (restored prefix plus its new suffix) is a lease this
                        // admission will stage. When that window conflicts,
                        // take the miss path and let placement find a free
                        // base; a valid request must not become
                        // `503 page_lease_busy` merely because a cached entry
                        // sits next to another lane's live range.
                        window.is_some_and(|window| {
                            restore_window_overlaps_live(&window, &live_windows)
                                || live_windows.iter().any(|&(base, pages)| {
                                    range_overlaps_alias(base, pages, &source.snapshot_pages)
                                })
                        })
                    };
                    if let Some(window) = window {
                        if source_state_conflicts {
                            miss_reason = "aliased_pages";
                        } else if lane_conflicts {
                            // The source is not pinned; its destination window
                            // overlaps an already-admitted lane on a static
                            // boot, or a pooled lane's owned suffix names an id
                            // the source's lease already holds (a pool alias).
                            // Naming this `in_use` conflated it with the
                            // pinned-source refusal and made receipts
                            // unattributable.
                            miss_reason = "window_overlap";
                        } else {
                            // Promote and pin before allocating: `alloc_slot_for`
                            // may reclaim the row it returns, and it must never
                            // take this source.
                            let mut entry = self.cached.remove(index).expect("selected entry");
                            let shared_read = entry.in_use;
                            let reuse_row =
                                self.hit_reuses_entry_row(&entry, shared_read, route, ownership);
                            entry.claim_reader();
                            // The entry's own row is this request's destination:
                            // no second reader may attach until the finalizer
                            // commits the extension (or invalidates the entry).
                            entry.row_reuse_inflight = reuse_row;
                            if shared_read {
                                self.metrics.session_shared_reads += 1;
                            }
                            self.prefix_seq += 1;
                            entry.last_used = self.prefix_seq;
                            entry.last_active_ms = self.cache_now_ms();
                            let (slot, page_base) = (entry.slot, window.page_base);
                            let len = entry.key.span();
                            let checkpoint_arm = entry.arm;
                            self.cached.push_front(entry);
                            let destination = if reuse_row {
                                self.metrics.session_row_reuses += 1;
                                Some(slot)
                            } else {
                                self.alloc_slot_for(lives, ids, budget, page_base)
                            };
                            if let Some(snapshot_slot) = destination {
                                let ticket = self.prefix_hook.grant_hit();
                                return Ok(PrefixAdmission {
                                    resume: crate::contract_stage::Resume {
                                        prefix_len: len,
                                        prefix_slot: slot,
                                        snapshot_slot,
                                        generation: self.admission_epoch(request_slot),
                                        page_base,
                                    },
                                    ticket: Some(ticket),
                                    view: Some(PrefixDecisionView::hit()),
                                    checkpoint_arm: Some(checkpoint_arm),
                                });
                            }
                            // No alias row for the hit's destination: release the
                            // source and run the full prefill instead of a 503.
                            // This is main's `cache_hit` fallback, now with the
                            // ticket closed truthfully as a miss.
                            self.release_prefix(slot);
                            self.prefix_hook.note_refusal("snapshot_capacity");
                            let snapshot_slot = self.fresh_snapshot_slot(
                                lives,
                                lane,
                                ids,
                                budget,
                                fresh_page_base,
                            )?;
                            let ticket = self.prefix_hook.grant_fresh();
                            return Ok(fresh_prefix_admission(
                                self.admission_epoch(request_slot),
                                Some(ticket),
                                snapshot_slot,
                                fresh_page_base,
                                Some(PrefixDecisionView {
                                    decision: "miss",
                                    reason: "snapshot_capacity",
                                }),
                            ));
                        }
                    } else {
                        miss_reason = "page_window";
                    }
                }
                self.prefix_hook.note_refusal(miss_reason);
                let snapshot_slot =
                    self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
                let ticket = self.prefix_hook.grant_fresh();
                let view = PrefixDecisionView {
                    decision: "miss",
                    reason: miss_reason,
                };
                return Ok(fresh_prefix_admission(
                    self.admission_epoch(request_slot),
                    Some(ticket),
                    snapshot_slot,
                    fresh_page_base,
                    Some(view),
                ));
            }
        }
        let snapshot_slot = self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
        let ticket = self.prefix_hook.grant_fresh();
        Ok(fresh_prefix_admission(
            self.admission_epoch(request_slot),
            Some(ticket),
            snapshot_slot,
            fresh_page_base,
            Some(PrefixDecisionView::from_policy(decision)),
        ))
    }

    pub(super) fn snapshot_alias(&self, slot: i64) -> Option<std::ops::Range<u32>> {
        snapshot_alias_at(self.snapshot_row_lo, &self.snapshot_pages, slot)
    }

    /// Give a reuse hit a fresh destination row when this request's prefill arm
    /// is not the arm that staged the entry.
    ///
    /// A hit admitted on its entry's own row writes that row with its own split
    /// snapshot, so the arm that runs is the arm the row will hold. The other
    /// arm's write cannot commit (`extend_prefix_in_place` refuses `arm`), and
    /// an uncommitted reuse invalidates the entry — a resident checkpoint lost
    /// for no reason when a fresh row would have left it intact. So the row is
    /// only reused when the arms agree; otherwise the entry keeps its
    /// checkpoint, the request takes a fresh destination row, and the resumed
    /// row stays this request's restore source.
    ///
    /// The arm is a staging fact, not an admission fact: an `--mtp` boot picks a
    /// one-lane lane's arm in `mtp_speculation_arm` after `prefix_admit` ran
    /// (`ArmReason::DenseCheckpoint` already forces the reverse case, a dense
    /// checkpoint read dense). The prefill cohort can also cross the mask
    /// limit after admission; the row actually staged decides reuse.
    ///
    /// Returns whether the destination moved. `resume` and the lane's own
    /// `resume` must both carry the new row: the finalizer releases it and the
    /// reused-row invalidation keys on `prefix_slot == snapshot_slot`.
    pub(super) fn settle_hit_destination_row(
        &mut self,
        resume: &mut crate::contract_stage::Resume,
        entry_arm: Option<StateArm>,
        arm: StateArm,
        ids: &[u32],
        budget: u32,
    ) -> bool {
        if resume.prefix_len == 0
            || resume.snapshot_slot != resume.prefix_slot
            || entry_arm == Some(arm)
        {
            return false;
        }
        // Reuse requires a pooled boot, and `cache_state_rows_for` marks a
        // pooled boot's ring unaliased (`aliased = kv_pool_pages == 0`): the
        // rows alias no KV page. So the fresh row needs no live-lane window
        // check — `reserved_snapshots` already names every live lane's row and
        // `allocate_snapshot_slot_where_releasing` skips cached entry rows. On
        // no free row the reuse is kept: the request is served, and the
        // existing uncommitted-reuse rule invalidates the entry if the split
        // snapshot moved it.
        let page_base = resume.page_base;
        let Ok(slot) = self.fresh_snapshot_slot(&[], 0, ids, budget, page_base) else {
            return false;
        };
        let prefix_slot = resume.prefix_slot;
        for entry in self
            .cached
            .iter_mut()
            .filter(|entry| entry.slot == prefix_slot)
        {
            entry.row_reuse_inflight = false;
        }
        resume.snapshot_slot = slot;
        serve_err!(
            "[  warn  ] Prefix.  hit at row {prefix_slot} keeps its checkpoint: this \
             request's prefill arm is {arm:?} and the entry's is {entry_arm:?}; its \
             destination row is {slot}"
        );
        true
    }

    /// Whether this boot has a snapshot ring at all. A paged boot without reuse
    /// has none (its only rows are scratch).
    pub(super) fn has_snapshot_ring(&self) -> bool {
        self.snapshot_row_lo > 0 && self.slot_hi >= self.slot_lo
    }

    /// Whether `slot` names a ring row. Dedicated rings have no alias, so this
    /// (not `snapshot_alias`) is the store/restore usability test.
    pub(super) fn snapshot_row_in_ring(&self, slot: i64) -> bool {
        self.has_snapshot_ring() && (self.slot_lo..=self.slot_hi).contains(&slot)
    }

    pub(super) fn live_windows(&self, lives: &[Live]) -> Vec<(i64, usize, i64)> {
        live_windows_for(self.page_tokens, lives)
    }

    /// The field view the shared ring allocator uses. `released` collects the
    /// entries ring pressure invalidated so the caller can clear their bytes.
    pub(super) fn snapshot_ring<'a>(
        &'a mut self,
        released: &'a mut Vec<CachedPrefix>,
    ) -> SnapshotRing<'a> {
        SnapshotRing {
            slot_lo: self.slot_lo,
            slot_hi: self.slot_hi,
            snapshot_row_lo: self.snapshot_row_lo,
            page_tokens: self.page_tokens,
            max_batch: self.max_batch,
            snapshot_pages: &self.snapshot_pages,
            next_slot: &mut self.next_slot,
            cached: &mut self.cached,
            reserved_snapshots: &mut self.reserved_snapshots,
            released,
        }
    }

    /// Choose a row that is safe for the candidate and every already admitted
    /// lane. The boot's static-window certificate guarantees this search cannot
    /// make a legal full/max-batch wave fit worse than the dedicated layout.
    pub(super) fn alloc_slot_for(
        &mut self,
        lives: &[Live],
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> Option<i64> {
        let mut released = Vec::new();
        let (slot, removed) = self
            .snapshot_ring(&mut released)
            .alloc_for(lives, ids, budget, page_base);
        self.clear_released_entries(released);
        if removed > 0 {
            // Ring pressure, not capacity policy: the reused row's state was
            // overwritten. Visible, never silent keeps it out of the
            // eviction counter).
            self.prefix_hook.invalidated(removed as u64);
        }
        slot
    }

    /// Check the candidate against every existing live lane before a fresh
    /// prefill evicts or writes anything. Earlier initial-wave lanes are in
    /// `lives`; continuous admission passes both those lanes and the survivors.
    ///
    /// The decision logic lives in [`lease_admission_with`] so a test can drive
    /// the same production path without a session; this wrapper only supplies
    /// the `Serving` fields and reports the invalidations.
    pub(super) fn lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()> {
        let mut released = Vec::new();
        let invalidated = lease_admission_with(
            LeaseState {
                page_tokens: self.page_tokens,
                snapshot_row_lo: self.snapshot_row_lo,
                snapshot_pages: &self.snapshot_pages,
                max_batch: self.max_batch,
                cached: &mut self.cached,
                reserved_snapshots: &mut self.reserved_snapshots,
                released: &mut released,
            },
            lives,
            ids,
            budget,
            resume,
            ceiling,
        )?;
        self.clear_released_entries(released);
        if invalidated > 0 {
            self.prefix_hook.invalidated(invalidated as u64);
        }
        Ok(())
    }

    /// The generation the next request's row carries. It must advance: the
    /// maintenance kernel publishes a completion record only for a command whose epoch
    /// matches the row's, so a server that always sent 1 admitted its first request and
    /// none after it (every later launch reported `valid=0` and sampled nothing).
    ///
    /// `slot` is the **physical** request slot. `Generation[slot]` is the
    /// device's per-slot epoch; the reference admission kernel requires
    /// `epoch > Generation[slot]`
    /// (`ignition/components/sampling.py::_admission_validate`), and a request
    /// that fails is not written to the row. Its sampling prefill then
    /// publishes nothing and the lane ends in the typed
    /// `sampling_no_publication` frame. Every admission path
    /// therefore calls this with the slot it was handed, never with a position
    /// into the live-lane vector.
    pub(super) fn next_generation(&mut self, slot: i64) -> i64 {
        // The slot's row starts at generation 1, so its first request claims 1 -
        // not 2. A request whose generation does not match its row's is never
        // admitted: its launches report `valid=0` and the completion stays empty.
        // Per-slot, because a sibling admitted into another slot must not move
        // this row's epoch (Flare stages generation 1 for both fresh slots).
        advance_generation(self.generations.entry(slot).or_insert(0))
    }

    /// Issue the epoch for an admission in `slot` and check that it advanced
    /// that **physical** slot.
    ///
    /// `slot` is both the key the per-slot issuer advances and the row the
    /// device will gate; taking one value makes it impossible to issue an
    /// epoch from one slot and stage it into another. An epoch that does not
    /// advance the slot's last one is counted and named here instead of
    /// surfacing only as the client's typed `sampling_no_publication`: a
    /// position lookup that returns another lane's slot produced exactly this
    /// .
    pub(super) fn admission_epoch(&mut self, slot: i64) -> i64 {
        let epoch = self.next_generation(slot);
        if std::env::var("EMBER_TRACE_ADMISSION").is_ok() {
            serve_out!("[ admission ] slot={slot} epoch={epoch}");
        }
        if let Some(previous) = self.last_admitted_epoch.insert(slot, epoch) {
            if epoch <= previous {
                self.metrics.admission_generation_regressions = self
                    .metrics
                    .admission_generation_regressions
                    .saturating_add(1);
                serve_err!(
                    "[  warn  ] Admission. slot {slot} epoch {epoch} does not advance \
                     {previous}; the device refuses the row and the prefill cannot publish"
                );
            }
        }
        epoch
    }

    /// Count and trace one suppressed session store.
    ///
    /// A `--session-cache off` boot has no session store to attribute: this
    /// returns before the map or the trace switch is touched, so the legacy
    /// `--prefix-cache` path is unchanged. `not_the_checkpoint` is the
    /// exception: it exists on the legacy `--prefix-cache --mtp` arm, whose
    /// store is real even though the session store is off, and a receipt must
    /// be able to attribute it. The counter moves on every other gate in
    /// [`Self::prefix_store`] and on every non-`Stored` insert outcome, one
    /// event per rank that dropped the entry.
    pub(super) fn note_session_store_suppressed(
        &mut self,
        snapshot_slot: i64,
        reason: &'static str,
    ) {
        if !self.session_cache && reason != "not_the_checkpoint" {
            return;
        }
        *self
            .metrics
            .session_store_suppressed
            .entry(reason)
            .or_insert(0) += 1;
        crate::serve_log::trace_store_suppressed(self.rank, self.generation, snapshot_slot, reason);
    }

    /// The `return` shape of [`Self::note_session_store_suppressed`].
    pub(super) fn suppress_session_store(
        &mut self,
        snapshot_slot: i64,
        reason: &'static str,
    ) -> bool {
        self.note_session_store_suppressed(snapshot_slot, reason);
        false
    }

    /// Publish the prefix a completed full-prefill request leaves in
    /// `snapshot_slot`, if a reader can use it. This is the only store path.
    ///
    /// Gates are product facts, not heuristics: reuse off, any image, audio, a
    /// resumed request, an incomplete PX1 identity and a prompt with no whole
    /// page all leave the cache untouched. An MTP lane stores from the same
    /// snapshot row its publisher-resume ladder wrote, so `--mtp` is not a
    /// gate here. A capacity refusal is reported as suppressed, never silently
    /// over-committed.
    ///
    /// `arm` is the arm whose prefill wrote that row: the entry records it. A
    /// dense-staged entry is stored on every boot; a one-lane speculative
    /// admission that selects it is forced to the dense prefill by
    /// `ArmReason::DenseCheckpoint`, so the probe's span is restorable instead
    /// of re-prefilled.
    ///
    /// `dense_structural` is true when the store's multi-lane prefill ran
    /// dense by construction (`ArmReason::MultiLane`).
    /// It is a debug invariant and the extension's re-stamp permission, not a
    /// store gate: a one-lane dense probe stores too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_store(
        &mut self,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        reasoning_expected: bool,
        snapshot_slot: i64,
        page_base: i64,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        page_count: usize,
        arm: StateArm,
        images: &[ember_core::VisionInputs],
        audio: bool,
    ) -> bool {
        self.prefix_store_with_dense(
            ids,
            cache_boundary,
            session_boundary,
            reasoning_expected,
            snapshot_slot,
            page_base,
            pages,
            lease,
            page_count,
            arm,
            images,
            audio,
            false,
        )
    }

    /// Clear the KV bytes a released snapshot row aliases (`strict` only).
    ///
    /// A row still owned by a cache entry is not released: the entry advertises
    /// the prefix those pages hold, so clearing would destroy a hit. Once no
    /// entry names the alias, the row's bytes are unowned and a later request
    /// must not inherit them. A failed clear is reported and retried on that
    /// later request's first-use pass, so it cannot turn into stale KV silently.
    pub(super) fn strict_release_alias(&mut self, snapshot_slot: i64) {
        // Same stop disposition: the clear fences the serving stream, which an
        // abandoned launch may still be queued on.
        if self.abandoned_launch {
            return;
        }
        if self.hygiene != KvHygiene::Strict {
            return;
        }
        let Some(alias) = self.snapshot_alias(snapshot_slot) else {
            return;
        };
        if alias.is_empty() || self.cached.iter().any(|entry| entry.names_alias(&alias)) {
            return;
        }
        let pool_pages: Vec<u64> = alias.clone().map(u64::from).collect();
        // The pool's dirty set is the fail-closed record for a page that was
        // handed out and released again. Mark the alias before the clear and
        // only clear the mark after the device accepted every memset.
        if let Some(pool) = self.kv_pool.as_ref() {
            let _ = pool.release_alias(&pool_pages);
        }
        match strict_release_alias_with(
            &self.s.cuda,
            self.stream,
            &self.kv_planes,
            Some(alias),
            &self.cached,
        ) {
            Ok(cleared) => {
                if let Some(pool) = self.kv_pool.as_ref() {
                    pool.alias_cleared(&pool_pages);
                }
                self.alias_pages_cleared = self.alias_pages_cleared.saturating_add(cleared);
                self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
                if std::env::var("EMBER_TRACE_HYGIENE").is_ok() {
                    serve_err!(
                        "[hygiene] strict cleared {cleared} alias page(s) for snapshot row \
                         {snapshot_slot} (alias total {})",
                        self.alias_pages_cleared
                    );
                }
            }
            Err(error) => serve_err!(
                "[  warn  ] Hygiene.  could not clear released snapshot alias {snapshot_slot}: {error:#}"
            ),
        }
    }

    /// Confirm a restore that completed. The hit counters and the reused
    /// tokens/pages move here and nowhere else, and the source pin and snapshot
    /// reservation are returned.
    pub(super) fn prefix_finish_hit(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        // A confirmed hit that did not invalidate its entry keeps that entry
        // resident. If the row was reused and no split snapshot moved it, the
        // in-flight marker must not survive the request: the next reader is
        // ordinary. An extension commit already cleared it; a refusal
        // invalidated the entry before this call.
        if prefix_slot == snapshot_slot {
            for entry in self
                .cached
                .iter_mut()
                .filter(|entry| entry.slot == prefix_slot)
            {
                entry.row_reuse_inflight = false;
            }
        }
        finish_prefix_hit(
            &mut self.prefix_hook,
            &mut self.cached,
            &mut self.reserved_snapshots,
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            self.page_tokens as u32,
        );
        let alias = self.snapshot_alias(snapshot_slot);
        claim_prefix_snapshot(&mut self.cached, snapshot_slot, alias);
        self.strict_release_alias(snapshot_slot);
    }

    /// [`Self::prefix_finish_hit_session_with_dense`] for a one-lane admission:
    /// an extension by the other arm keeps the old checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_finish_hit_session(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        reasoning_expected: bool,
        has_media: bool,
        arm: StateArm,
    ) {
        self.prefix_finish_hit_session_with_dense(
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            ids,
            cache_boundary,
            session_boundary,
            pages,
            lease,
            reasoning_expected,
            has_media,
            arm,
            false,
        );
    }

    /// Confirm a completed full prefill. A suppressed store is still a
    /// completed miss; only an inserted entry moves `stores`.
    pub(super) fn prefix_finish_miss(
        &mut self,
        ticket: Option<Ticket>,
        stored: bool,
        snapshot_slot: i64,
    ) {
        finish_prefix_miss(
            &mut self.prefix_hook,
            &mut self.reserved_snapshots,
            ticket,
            stored,
            snapshot_slot,
        );
        self.strict_release_alias(snapshot_slot);
    }

    /// Abandon an admission without executing it: a failure, a cancellation or
    /// a lease refusal. The ticket closes as a release, never as a hit or a
    /// miss, and both leases return.
    pub(super) fn prefix_abandon(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        // A hit that moved its entry's own row never reaches the finalizer on
        // this path. The split snapshot may already have rewritten that row,
        // so the entry cannot stay advertised at the old span.
        self.invalidate_reused_row(
            prefix_slot,
            snapshot_slot,
            "its request was abandoned before the extension committed",
        );
        abandon_prefix_admission(
            &mut self.prefix_hook,
            &mut self.cached,
            &mut self.reserved_snapshots,
            ticket,
            prefix_slot,
            snapshot_slot,
        );
        self.strict_release_alias(snapshot_slot);
    }

    /// Close an admission whose hit the request refused and whose replacement
    /// full prefill completed: the hit ticket closes as a release, the admitted
    /// source slot's read lease returns, and its snapshot row is given back. A
    /// hit ticket cannot be reported as a miss (`prefix_hook` I4), so the
    /// replacement prefill makes no miss claim.
    pub(super) fn finish_prefix_refused(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.invalidate_reused_row(
            prefix_slot,
            snapshot_slot,
            "its restore was refused before the extension committed",
        );
        finish_prefix_refused(
            &mut self.prefix_hook,
            &mut self.cached,
            &mut self.reserved_snapshots,
            ticket,
            prefix_slot,
            snapshot_slot,
        );
        self.strict_release_alias(snapshot_slot);
    }

    /// The prefix counters plus the gauges derived from the real entries and
    /// the boot's mapped page plane. `None` when caching is off, where the
    /// metrics document must stay the legacy one.
    pub(super) fn prefix_metrics_view(&self) -> Option<PrefixMetricsView> {
        let boot = self.prefix_boot.as_ref()?;
        let mut view =
            prefix_metrics_view_from(&self.cached, self.page_tokens, boot, &self.prefix_hook);
        view.snapshot_rows_reserved = self.reserved_snapshots.len() as u64;
        view.session_cache = self.session_cache && self.contract;
        Some(view)
    }

    /// The `/metrics` view of this boot's hygiene work. The clear counters are
    /// `Serving`'s own because the static allocator has no `PagePool`; only the
    /// reserved-page gauge comes from the pool.
    pub(super) fn hygiene_counters(&self) -> HygieneCounters {
        HygieneCounters {
            active: self.hygiene != KvHygiene::Off,
            pages_cleared_on_reuse: self.pages_cleared_on_reuse,
            alias_pages_cleared: self.alias_pages_cleared,
            reserved_pages: self
                .kv_pool
                .as_ref()
                .map_or(0, |pool| pool.stats().reserved_pages),
        }
    }

    /// Render both `/metrics` documents and hand them to the front's cache.
    ///
    /// The dispatch thread calls this before the poll front starts and after
    /// every wave, so `GET /metrics` is answered on the front's own thread and
    /// does not queue behind a cohort. Rendering is the same code
    /// the rank route uses, so the two documents cannot drift.
    pub(super) fn publish_metrics_snapshot(&self) {
        let Some(snapshot) = self.metrics_snapshot.as_ref() else {
            return;
        };
        let prefix = self.prefix_metrics_view();
        let hygiene = self.hygiene_counters();
        // The Engram residency series is left out of the published snapshot:
        // the pass moves without a wave, so the front appends its live values
        // when it answers (`serve/front.rs`). Every other counter only moves
        // when the dispatch thread handles a request, which republishes this.
        let resident = EngramResidentCounters::default();
        let text = metrics_body_serving(
            &self.metrics,
            self.kv_pool.as_ref(),
            prefix.as_ref(),
            hygiene,
            resident,
        );
        let json = metrics_json_serving(
            &self.metrics,
            self.kv_pool.as_ref(),
            prefix.as_ref(),
            hygiene,
            resident,
        )
        .to_string();
        snapshot.publish(text, json);
    }

    /// Count lanes the front classified into an admission cohort. `initial` is
    /// a wave-start cohort, `join` a lane adopted into a running continuous
    /// wave, and `single` an untagged generation row. The class names the
    /// cohort decision, not whether the rank later admitted the lane.
    pub(super) fn note_admission_class(&mut self, class: &'static str, lanes: usize) {
        if lanes == 0 {
            return;
        }
        let count = self.metrics.admission_classes.entry(class).or_insert(0);
        *count = count.saturating_add(lanes as u64);
    }

    /// End the read lease a hit took on its source entry. The suffix and decode
    /// may have updated pages after the advertised prefix, but the prefix pages
    /// themselves remain the bytes the entry names, so the entry stays reusable.
    pub(super) fn release_prefix(&mut self, prefix_slot: i64) {
        let retired = unpin_prefix(&mut self.cached, prefix_slot);
        if retired != 0 {
            self.prefix_hook.invalidated(retired as u64);
        }
    }

    /// Drop an entry whose own row a live reuse hit may have moved.
    ///
    /// Every path that ends such a hit without a committed in-place extension
    /// calls this: an abandon (client gone, wave release), a refused snapshot,
    /// or a finalizer that never attempted the extension. The split snapshot
    /// may already have rewritten the row at the request's later boundary, so
    /// keeping the entry would make the next restore fail its consumed check.
    /// `snapshot_slot == prefix_slot` is the admission shape's proof that the
    /// row is reused; a miss has `prefix_slot == 0`, so it can never name an
    /// unrelated slot-zero entry. Returns whether this call invalidated it.
    pub(super) fn invalidate_reused_row(
        &mut self,
        prefix_slot: i64,
        snapshot_slot: i64,
        reason: &str,
    ) -> bool {
        if prefix_slot != snapshot_slot {
            return false;
        }
        let flagged = self
            .cached
            .iter()
            .any(|entry| entry.slot == prefix_slot && entry.row_reuse_inflight && !entry.poisoned);
        if !flagged {
            return false;
        }
        self.invalidate_prefix_entry(prefix_slot, reason);
        true
    }
}

#[cfg(test)]
pub(crate) fn evict_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> usize {
    evict_pages_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_fresh_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    evict_fresh_pages_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_restore_suffix(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    source_slot: i64,
) -> Result<usize> {
    evict_restore_suffix_releasing(cached, base, pages, source_slot, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_snapshot_write(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    evict_snapshot_write_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_fresh_lane_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    lives: &[Live],
) -> Result<usize> {
    evict_fresh_lane_pages_releasing(cached, lives, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn lease_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    active: impl IntoIterator<Item = (i64, usize)>,
    base: i64,
    pages: usize,
    fresh: bool,
) -> Result<usize> {
    lease_pages_releasing(cached, active, base, pages, fresh, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn allocate_snapshot_slot_where(
    slot_lo: i64,
    slot_hi: i64,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    usable: impl FnMut(i64) -> bool,
) -> Option<i64> {
    allocate_snapshot_slot_where_releasing(
        slot_lo,
        slot_hi,
        next_slot,
        cached,
        reserved,
        usable,
        &mut Vec::new(),
    )
}

#[cfg(test)]
pub(crate) fn invalidate_prefix_cache_for_media(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    invalidate_prefix_cache_for_media_releasing(cached, base, pages, &mut Vec::new())
}
